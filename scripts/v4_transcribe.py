"""通用本地离线 Whisper 英文转写器（按 5 分钟分块解码，内存峰值 <40MB，防 OOM）。

输入：<project_dir>/_tv_cache/tvNN.mp4（或 audio/tvNN.mp3）
输出：<project_dir>/transcripts/tvNN.txt 与 tvNN.json

用法：
  python v4_transcribe.py --project-dir <PROJ> [--cases 29 30 31] [--model small] [--force]
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_common  # noqa: E402


def load_audio_16k(media_path: Path) -> np.ndarray:
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(media_path), "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(r.stdout, dtype=np.float32)


def fmt_mmss(sec: float) -> str:
    m = int(sec) // 60
    s = sec - m * 60
    return f"{m:02d}:{s:04.1f}"


def timed_lines(segment, split_words):
    words = segment.words if split_words else []
    if not words:
        yield segment.start, segment.end, segment.text.strip()
        return
    first = 0
    for i, word in enumerate(words):
        span = word.end - words[first].start
        last = i + 1 == len(words)
        paused = not last and words[i + 1].start - word.end >= 0.55
        sentence = word.word.rstrip().endswith((".", "?", "!"))
        if last or paused or span >= 9 or (span >= 2 and sentence):
            text = "".join(entry.word for entry in words[first:i + 1]).strip()
            yield words[first].start, word.end, text
            first = i + 1


def main(load_model=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", required=True)
    ap.add_argument("--cases", type=int, nargs="*", default=[])
    ap.add_argument("--model", default="small")
    ap.add_argument("--cuda-dir", default="")
    ap.add_argument("--batch-size", type=int, default=1, help="并行识别的语音片段数")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("--batch-size 须大于或等于 1")

    proj = v4_common.load_project(args.project_dir)
    pdir = proj["project_dir"]
    if proj["asr_pkg"].is_dir() and str(proj["asr_pkg"]) not in sys.path:
        sys.path.insert(0, str(proj["asr_pkg"]))
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    from faster_whisper import WhisperModel

    tv_dir = pdir / "_tv_cache"
    out_dir = pdir / "transcripts"
    out_dir.mkdir(exist_ok=True)

    if args.cases:
        cids = sorted(args.cases)
    else:
        cids = sorted(int(p.stem[2:]) for p in tv_dir.glob("tv*.mp4") if p.stem[2:].isdigit())

    todo = [c for c in cids if args.force or not ((out_dir / f"tv{c:02d}.txt").is_file() and (out_dir / f"tv{c:02d}.json").is_file())]
    lang = proj.get("source_lang", "en")
    t_lang = None if lang in ("", "auto") else lang
    print(f"[ASR] Total cases={len(cids)}, already ready={len(cids)-len(todo)}, todo={todo}, lang={lang}", flush=True)
    if not todo:
        return

    if load_model is None:
        dev, ctype = "cpu", "int8"
        if args.cuda_dir:
            croot = Path(args.cuda_dir) / "nvidia"
            if croot.is_dir():
                for b in croot.glob("*/bin"):
                    if b.is_dir():
                        os.add_dll_directory(str(b))
                        os.environ["PATH"] = str(b) + os.pathsep + os.environ.get("PATH", "")
                dev, ctype = "cuda", "float16"
        try:
            model = WhisperModel(
                args.model,
                device=dev,
                compute_type=ctype,
                download_root=str(proj["whisper_dir"]),
                cpu_threads=6,
                local_files_only=True,
            )
            print(f"[ASR] Loaded {args.model} on {dev} ({ctype})", flush=True)
        except Exception as e:
            print(f"[ASR] CUDA load failed ({e}), falling back to CPU int8", flush=True)
            model = WhisperModel(
                args.model,
                device="cpu",
                compute_type="int8",
                download_root=str(proj["whisper_dir"]),
                cpu_threads=6,
                local_files_only=True,
            )
    else:
        model = load_model(proj, args.model)

    transcribe_options = {}
    if args.batch_size > 1:
        from faster_whisper import BatchedInferencePipeline
        model = BatchedInferencePipeline(model=model)
        transcribe_options["batch_size"] = args.batch_size
        transcribe_options["word_timestamps"] = True

    ok, fail = [], []
    for cid in todo:
        src = pdir / "audio" / f"tv{cid:02d}.mp3"
        if not src.is_file():
            src = tv_dir / f"tv{cid:02d}.mp4"
        if not src.is_file():
            print(f"  [MISS] tv{cid:02d}", flush=True)
            fail.append(cid)
            continue
        t0 = time.time()
        try:
            a = load_audio_16k(src)
            total_dur = len(a) / 16000.0
            chunk_n = 300 * 16000
            segs = []
            lines = [f"# Case {cid:02d} ({lang}) ASR Transcript (dur={total_dur:.1f}s, model={args.model})", ""]
            for off in range(0, len(a), chunk_n):
                chunk = a[off : off + chunk_n]
                if len(chunk) < 1600:
                    continue
                off_s = off / 16000.0
                it, _ = model.transcribe(chunk, language=t_lang, beam_size=1, vad_filter=True,
                                         condition_on_previous_text=False,
                                         vad_parameters={"min_silence_duration_ms": 400},
                                         **transcribe_options)
                for s in it:
                    for start, end, txt in timed_lines(s, args.batch_size > 1):
                        if not txt:
                            continue
                        st = round(float(start) + off_s, 2)
                        ed = round(float(end) + off_s, 2)
                        segs.append({"start": st, "end": ed, "text": txt})
                        lines.append(f"[{st:06.1f}-{ed:06.1f} | {fmt_mmss(st)}] {txt}")
                del chunk
                gc.collect()
            del a
            gc.collect()
            (out_dir / f"tv{cid:02d}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (out_dir / f"tv{cid:02d}.json").write_text(
                json.dumps({"case_id": cid, "duration": round(total_dur, 2), "segments": segs}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"  [ASR OK] tv{cid:02d}: {len(segs)} segs in {time.time()-t0:.1f}s", flush=True)
            ok.append(cid)
        except Exception as e:  # noqa: BLE001
            print(f"  [ASR FAIL] tv{cid:02d}: {e}", flush=True)
            fail.append(cid)
    print(f"=== ASR DONE: OK={ok} FAIL={fail} ===", flush=True)
    if fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
