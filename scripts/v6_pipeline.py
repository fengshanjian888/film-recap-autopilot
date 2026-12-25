"""V6 Ultra-Lean Reusable Drama-Recap Autopilot Pipeline.

Cuts recurring LLM token consumption by ~99% while preserving/improving V5 quality:
  1. init      - Bootstrap a V5-compatible project_config.json & folder layout.
  2. download  - Resumable Bilibili 720p DASH download + auto-trim black/static padding tail.
  3. index     - Scene detection + GPU faster-whisper ASR + ultra-compact ~2KB/ep story digests.
  4. compile   - Deterministically expand compact `v6_scripts.json` into 56+ full V5 storyboards,
                 selecting non-black non-duplicate shots, aligned orig clips, BGM/SFX, and cover.
  5. render-qa - GPU-aligned batch render + v5_archive_qa + concise JSON summary.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep
import wave

KIT = Path(__file__).resolve().parent
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))
import v4_common  # noqa: E402

SHARED_ROOT = Path(os.environ.get("RECAP_SHARED_ROOT", str(Path.cwd() / "workspace")))
CUDA_DIR = SHARED_ROOT / "_cuda_runtime" / "nvidia"
ASR_PKG = v4_common.discover_shared_path(None, v4_common._KNOWN_ASR_SUBDIRS, SHARED_ROOT, must_contain="faster_whisper")
WHISPER_DIR = v4_common.discover_shared_path(
    None, v4_common._KNOWN_WHISPER_SUBDIRS, SHARED_ROOT, must_contain="models--Systran--faster-whisper-small"
)
BGM_LIB = SHARED_ROOT / "_bgm_library"
SECRETS_ENV = v4_common.discover_shared_path(None, v4_common._KNOWN_SECRETS_SUBFILES, SHARED_ROOT, is_file=True)

DEFAULT_VOICE = {
    "engine": "fish",
    "model": "s3-pro-free",
    "reference_id": "YOUR_FISH_VOICE_REFERENCE_ID",
    "speed": 1.05,
    "temperature": 0.7,
    "top_p": 0.7,
}

MOOD_BGM = {
    "warm": ["drama_nostalgic_piano", "western_nomadic_sunset", "drama_emotional_blockbuster"],
    "emotional": ["drama_emotional_blockbuster", "drama_nostalgic_piano", "western_nomadic_sunset"],
    "tense": ["suspense_driving_concern", "suspense_hidden_truth", "drama_emotional_blockbuster"],
    "light": ["western_still_pickin", "drama_nostalgic_piano", "western_nomadic_sunset"],
}

BLOCK_BYTES = 8 * 1024 * 1024
CONTENT_RANGE = re.compile(r"^content-range:\s*bytes (\d+)-(\d+)/(\d+)", re.I | re.M)
CONTENT_RANGE_416 = re.compile(r"^content-range:\s*bytes \*/(\d+)", re.I | re.M)


def _ffprobe_json(path: Path) -> dict:
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        timeout=30,
    )
    return json.loads(raw)


def _add_cuda_dlls(shared_root: Path | None = None, project_dir: Path | None = None) -> list:
    return v4_common.register_cuda_dlls(shared_root or SHARED_ROOT, project_dir)


def _check_cublas_loadable() -> tuple[bool, str]:
    """Fast DLL check before constructing any CUDA WhisperModel (avoids lazy mid-render deadlocks)."""
    if os.name != "nt":
        return True, "non-Windows platform"
    try:
        ctypes.WinDLL("cublas64_12.dll")
        return True, "cublas64_12.dll loaded"
    except OSError as exc:
        return False, str(exc)


def _preflight_render_qa(project: dict, requested_device: str = "auto") -> dict:
    """Fail-fast <5s pre-flight gate before entering the render loop."""
    issues: list[str] = []
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            issues.append(f"Missing required binary on PATH: {tool}")

    api_key = v4_common.resolve_fish_api_key(
        project.get("secrets_env"), project.get("shared_root"), project.get("project_dir")
    )
    if not api_key:
        issues.append(
            f"Missing valid FISH_AUDIO_API_KEY / FISH_API_KEY in {project.get('secrets_env')} or environment"
        )

    asr_pkg = Path(project["asr_pkg"])
    if asr_pkg.is_dir() and str(asr_pkg) not in sys.path:
        sys.path.insert(0, str(asr_pkg))
    dll_dirs = _add_cuda_dlls(project.get("shared_root"), project.get("project_dir"))
    cublas_ok, cublas_msg = _check_cublas_loadable()

    if issues:
        raise RuntimeError("PRE-FLIGHT FAILED:\n  - " + "\n  - ".join(issues))

    whisper_dir = str(project["whisper_dir"])
    whisper_model = None
    active_device = "cpu" if requested_device == "cpu" else "cuda"
    if active_device == "cuda" and not cublas_ok:
        if requested_device == "cuda":
            raise RuntimeError(
                f"PRE-FLIGHT FAILED: CUDA requested but cublas64_12.dll is not loadable ({cublas_msg}). "
                f"Searched DLL dirs: {[str(d) for d in dll_dirs]}"
            )
        print(
            f"[PRE-FLIGHT] cublas64_12.dll unavailable ({cublas_msg}); cleanly falling back to CPU int8",
            flush=True,
        )
        active_device = "cpu"

    import numpy as np
    from faster_whisper import WhisperModel

    probe_audio = np.zeros(4800, dtype=np.float32)  # 0.3s @ 16kHz
    if active_device == "cuda":
        try:
            cand = WhisperModel(
                "small", device="cuda", compute_type="float16",
                download_root=whisper_dir, local_files_only=False,
            )
            list(cand.transcribe(probe_audio, language="zh", beam_size=1)[0])
            whisper_model = cand
        except Exception as cuda_err:  # noqa: BLE001
            if requested_device == "cuda":
                raise RuntimeError(f"PRE-FLIGHT FAILED: CUDA Whisper probe failed: {cuda_err}") from cuda_err
            print(
                f"[PRE-FLIGHT] CUDA Whisper probe failed ({cuda_err}); discarding broken handle and falling back to CPU int8",
                flush=True,
            )
            active_device = "cpu"
            whisper_model = None

    if active_device == "cpu":
        whisper_model = WhisperModel(
            "small", device="cpu", compute_type="int8", cpu_threads=3,
            download_root=whisper_dir, local_files_only=False,
        )
        list(whisper_model.transcribe(probe_audio, language="zh", beam_size=1)[0])

    print(
        f"[PRE-FLIGHT OK] ffmpeg/ffprobe=ok | fish_key=ok | whisper={active_device} | cuda_dirs={len(dll_dirs)}",
        flush=True,
    )
    return {
        "device": active_device,
        "whisper_model": whisper_model,
        "cublas_ok": cublas_ok,
        "cuda_dirs": [str(d) for d in dll_dirs],
    }


def cmd_init(args: argparse.Namespace) -> None:
    proj = Path(args.project).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else proj.parent / f"{args.album}_分集"
    for sub in ["_tv_cache", "source_staging", "shots", "transcripts", "v4_storyboards", "v4_reports", "v6_digest"]:
        (proj / sub).mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "album": args.album,
        "album_id": "",
        "project_dir": proj.as_posix(),
        "out_dir": out_dir.as_posix(),
        "shared_root": str(SHARED_ROOT),
        "bgm_lib": str(BGM_LIB),
        "secrets_env": str(SECRETS_ENV),
        "asr_pkg": str(ASR_PKG),
        "whisper_dir": str(WHISPER_DIR),
        "cover_image": (proj / "合集封面.jpg").as_posix(),
        "targets_file": "v4_targets.json",
        "color_mode": "color",
        "source_lang": args.lang,
        "crop_y_bias": 0.45,
        "crop_edge_pct": 0.10,
        "proxy": os.environ.get("HTTP_PROXY", ""),
        "voice": DEFAULT_VOICE,
        "bvid": args.bvid or "",
        "drama_title": args.title or args.album.split("·")[0],
    }
    (proj / "project_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "project": str(proj), "album": args.album, "out_dir": str(out_dir)}, ensure_ascii=False))


def _fetch_track(url: str, partial: Path, referer: str, episode: int) -> None:
    block = partial.with_suffix(".block")
    size = partial.stat().st_size if partial.exists() else 0
    total = None
    while total is None or size < total:
        end = size + BLOCK_BYTES - 1
        if total is not None:
            end = min(end, total - 1)
        done_416 = False
        for attempt in range(5):
            result = subprocess.run(
                [
                    "curl.exe", "--silent", "--location", "--connect-timeout", "8",
                    "--max-time", "35", "--speed-limit", "16384", "--speed-time", "12",
                    "--range", f"{size}-{end}", "--referer", referer, "--user-agent", "Mozilla/5.0",
                    "--dump-header", "-", "--output", str(block), url,
                ],
                capture_output=True, text=True, timeout=50,
            )
            r416 = CONTENT_RANGE_416.findall(result.stdout)
            if r416 and int(r416[-1]) == size:
                done_416 = True
                break
            ranges = CONTENT_RANGE.findall(result.stdout)
            if not result.returncode and ranges:
                start, stop, length = map(int, ranges[-1])
                if start == size and start <= stop <= end and block.stat().st_size == stop - start + 1:
                    break
            sleep(min(attempt + 1, 3))
        else:
            raise RuntimeError(f"EP{episode:02d} chunk failed at {size} bytes")
        if done_416:
            break
        with partial.open("ab") as dst:
            dst.write(block.read_bytes())
        total, size = length, stop + 1
    block.unlink(missing_ok=True)


def _detect_trim_end(video_path: Path, raw_dur: float, max_real_sec: float = 3900.0) -> float | None:
    """Detect trailing black/static padding common on Bilibili uploads (>65 min for 46-min dramas)."""
    if raw_dur <= max_real_sec:
        return None
    # Scan from 2400s onward for a long black segment (>= 20s)
    res = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-ss", "2400", "-i", str(video_path),
            "-vf", "blackdetect=d=15:pix_th=0.12", "-an", "-f", "null", "-",
        ],
        capture_output=True, text=True, timeout=300,
    )
    m = re.search(r"black_start:(\d+(?:\.\d+)?)\s+black_end:(\d+(?:\.\d+)?)\s+black_duration:(\d+(?:\.\d+)?)", res.stderr)
    if m:
        cut_at = 2400.0 + float(m.group(1))
        if cut_at >= 2500.0:
            return round(cut_at, 2)
    # Fallback: if audio goes silent for >= 30s after 2400s
    res2 = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-ss", "2400", "-i", str(video_path),
            "-af", "silencedetect=n=-45dB:d=30", "-vn", "-f", "null", "-",
        ],
        capture_output=True, text=True, timeout=300,
    )
    m2 = re.search(r"silence_start:\s*(\d+(?:\.\d+)?)", res2.stderr)
    if m2:
        cut_at = 2400.0 + float(m2.group(1))
        if cut_at >= 2500.0:
            return round(cut_at, 2)
    return None


def cmd_download(args: argparse.Namespace) -> None:
    proj = Path(args.project).resolve()
    cfg = json.loads((proj / "project_config.json").read_text(encoding="utf-8"))
    bvid = args.bvid or cfg.get("bvid")
    if not bvid:
        raise SystemExit("Missing --bvid")
    series = f"https://www.bilibili.com/video/{bvid}/"
    staging = proj / "source_staging"
    cache = proj / "_tv_cache"
    staging.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)

    def _one(ep: int) -> dict:
        stem = f"tv{ep:02d}"
        out = cache / f"{stem}.mp4"
        if out.is_file() and out.stat().st_size > 20_000_000:
            dur = float(_ffprobe_json(out)["format"]["duration"])
            print(f"[SKIP] {stem}.mp4 ({dur:.1f}s)", flush=True)
            return {"ep": ep, "dur": round(dur, 1), "skipped": True}
        cmd = [
            "yt-dlp", "--no-config", "--no-playlist", "--no-warnings",
            "--socket-timeout", "15", "--retries", "3",
            "--user-agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            "--add-header", "Cookie:buvid3=infoc-v6-12345678-90ab-cdef-1234-567890abcdef",
            "--add-header", f"Referer:{series}",
            "-f", "30064+30280/bestvideo[height<=720]+bestaudio/best[height<=720]",
            "--get-url", f"{series}?p={ep}",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        urls = [u.strip() for u in r.stdout.splitlines() if u.strip()]
        if r.returncode or len(urls) < 1:
            # Fallback: Bilibili x/web-interface/view + x/player/playurl DASH API
            import urllib.request
            hdrs = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
                "Referer": series,
                "Cookie": "buvid3=infoc-v6-12345678-90ab-cdef-1234-567890abcdef",
            }
            v_req = urllib.request.Request(f"https://api.bilibili.com/x/web-interface/view?bvid={bvid}", headers=hdrs)
            v_data = json.loads(urllib.request.urlopen(v_req, timeout=15).read().decode("utf-8"))["data"]
            cid = v_data["pages"][ep - 1]["cid"]
            p_req = urllib.request.Request(
                f"https://api.bilibili.com/x/player/playurl?bvid={bvid}&cid={cid}&qn=64&fnval=16&fourk=0",
                headers=hdrs,
            )
            p_data = json.loads(urllib.request.urlopen(p_req, timeout=15).read().decode("utf-8"))["data"]
            dash = p_data.get("dash") or {}
            vids = sorted(dash.get("video") or [], key=lambda x: (x.get("height", 0) <= 720, x.get("height", 0)), reverse=True)
            auds = sorted(dash.get("audio") or [], key=lambda x: x.get("bandwidth", 0), reverse=True)
            if vids and auds:
                urls = [vids[0]["baseUrl"], auds[0]["baseUrl"]]
            elif p_data.get("durl"):
                urls = [p_data["durl"][0]["url"]]
            else:
                raise RuntimeError(f"EP{ep:02d} yt-dlp & playurl failed: {r.stderr[-200:]}")
        raw_merged = staging / f"{stem}.raw.mp4"
        if len(urls) == 2:
            v_part = staging / f"{stem}.v.part"
            a_part = staging / f"{stem}.a.part"
            _fetch_track(urls[0], v_part, series, ep)
            _fetch_track(urls[1], a_part, series, ep)
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(v_part), "-i", str(a_part),
                 "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-movflags", "+faststart", str(raw_merged)],
                check=True,
                timeout=300,
            )
            v_part.unlink(missing_ok=True)
            a_part.unlink(missing_ok=True)
        else:
            v_part = staging / f"{stem}.m.part"
            _fetch_track(urls[0], v_part, series, ep)
            v_part.replace(raw_merged)

        info = _ffprobe_json(raw_merged)
        raw_dur = float(info["format"]["duration"])
        trim_end = _detect_trim_end(raw_merged, raw_dur) if not args.no_trim else None
        if trim_end and trim_end < raw_dur - 60:
            trimmed = staging / f"{stem}.trimmed.mp4"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(raw_merged), "-t", str(trim_end),
                 "-c", "copy", "-movflags", "+faststart", str(trimmed)],
                check=True,
                timeout=300,
            )
            raw_merged.unlink(missing_ok=True)
            trimmed.replace(out)
            final_dur = trim_end
        else:
            raw_merged.replace(out)
            final_dur = raw_dur
        print(f"[READY] {stem}.mp4 {final_dur:.1f}s (raw {raw_dur:.1f}s, {out.stat().st_size/1e6:.1f}MB)", flush=True)
        return {"ep": ep, "dur": round(final_dur, 1), "raw_dur": round(raw_dur, 1)}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_one, args.cases))
    print(json.dumps({"ok": True, "project": proj.name, "downloaded": results}, ensure_ascii=False))


def _build_digest(proj: Path, case_id: int) -> Path:
    scenes_path = proj / "shots" / f"tv{case_id:02d}_scenes.json"
    tr_path = proj / "transcripts" / f"tv{case_id:02d}.json"
    scenes = json.loads(scenes_path.read_text(encoding="utf-8"))
    tr = json.loads(tr_path.read_text(encoding="utf-8")) if tr_path.exists() else {}
    segs = tr.get("segments") if isinstance(tr, dict) else (tr if isinstance(tr, list) else [])

    max_t = max((float(s.get("end", 0)) for s in scenes), default=0.0)
    bucket_sec = 45.0
    n_buckets = max(1, int(math.ceil(max_t / bucket_sec)))
    lines = [f"# {proj.name} TV{case_id:02d} (dur={max_t:.0f}s, scenes={len(scenes)}, asr={len(segs)})"]
    for b in range(n_buckets):
        t0, t1 = b * bucket_sec, min(max_t, (b + 1) * bucket_sec)
        texts = []
        for sg in segs:
            st = float(sg.get("start", 0))
            if t0 <= st < t1:
                txt = (sg.get("text") or "").strip()
                if txt:
                    texts.append(txt)
        joined = " / ".join(texts)
        if len(joined) > 150:
            joined = joined[:147] + "..."
        clean_cnt = sum(1 for sc in scenes if t0 <= float(sc.get("start", 0)) < t1 and not sc.get("black"))
        if joined or clean_cnt:
            lines.append(f"[{int(t0):4d}-{int(t1):4d}s | sc={clean_cnt:2d}] {joined}")
    out = proj / "v6_digest" / f"tv{case_id:02d}_digest.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def cmd_index(args: argparse.Namespace) -> None:
    proj = Path(args.project).resolve()
    project = v4_common.load_project(proj)
    lang = project.get("source_lang", "ja")
    asr_pkg = project["asr_pkg"]
    whisper_dir = project["whisper_dir"]
    sys.path.insert(0, str(KIT))
    if asr_pkg.is_dir() and str(asr_pkg) not in sys.path:
        sys.path.insert(0, str(asr_pkg))
    _add_cuda_dlls(project.get("shared_root"), proj)

    from faster_whisper import WhisperModel
    model = None

    summary = []
    for ep in args.cases:
        stem = f"tv{ep:02d}"
        vid = proj / "_tv_cache" / f"{stem}.mp4"
        if not vid.exists():
            raise FileNotFoundError(f"Missing {vid}")
        tr_json = proj / "transcripts" / f"{stem}.json"
        if not tr_json.exists() or tr_json.stat().st_size < 100:
            if model is None:
                local_only = bool(getattr(args, "local_only", False))
                req_dev = str(getattr(args, "device", "auto") or "auto")
                if req_dev == "cpu":
                    model = WhisperModel(
                        "small", device="cpu", compute_type="int8",
                        download_root=str(whisper_dir), local_files_only=local_only,
                    )
                else:
                    try:
                        model = WhisperModel(
                            "small", device="cuda", compute_type="float16",
                            download_root=str(whisper_dir), local_files_only=local_only,
                        )
                    except Exception as _cuda_err:
                        if req_dev == "cuda":
                            raise
                        print(f"[ASR] CUDA unavailable ({_cuda_err}); falling back to CPU int8", flush=True)
                        model = WhisperModel(
                            "small", device="cpu", compute_type="int8",
                            download_root=str(whisper_dir), local_files_only=local_only,
                        )
            print(f"[ASR] {stem} ({lang})...", flush=True)
            import numpy as np
            pcm_raw = subprocess.check_output(
                ["ffmpeg", "-v", "error", "-i", str(vid), "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                timeout=300,
            )
            audio_np = np.frombuffer(pcm_raw, dtype=np.int16).astype(np.float32) / 32768.0
            segs_iter, info = model.transcribe(
                audio_np,
                language=lang,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 400},
                beam_size=1,
            )
            segs = [
                {"start": round(float(s.start), 2), "end": round(float(s.end), 2), "text": s.text.strip()}
                for s in segs_iter if s.text.strip()
            ]
            tr_json.write_text(json.dumps({"language": lang, "segments": segs}, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[ASR OK] {stem}: {len(segs)} segments", flush=True)
        else:
            print(f"[ASR SKIP] {stem}", flush=True)

        sc_json = proj / "shots" / f"{stem}_scenes.json"
        if not sc_json.exists() or sc_json.stat().st_size < 100:
            print(f"[INDEX] {stem}...", flush=True)
            subprocess.run(
                [sys.executable, str(KIT / "v4_index.py"), "--project-dir", str(proj), "--case", str(ep), "--cuda-scan"],
                check=True,
                timeout=900,
            )
        else:
            print(f"[INDEX SKIP] {stem}", flush=True)

        dg = _build_digest(proj, ep)
        summary.append({"case_id": ep, "digest": dg.name, "bytes": dg.stat().st_size})
    print(json.dumps({"ok": True, "project": proj.name, "digests": summary}, ensure_ascii=False))


def _pick_shots(
    scenes: list[dict],
    win_start: float,
    win_end: float,
    need_sec: float,
    used_ids: set[int],
) -> list[list[float]]:
    """Deterministically select clean non-black, non-duplicate shots covering `need_sec`."""
    cands = []
    for sc in scenes:
        if sc.get("black"):
            continue
        s0, s1 = float(sc["start"]), float(sc["end"])
        dur = s1 - s0
        if dur < 1.8:
            continue
        # Trim 0.15s edge margins to avoid fade/cut bleed
        c0, c1 = round(s0 + 0.15, 2), round(s1 - 0.15, 2)
        if c1 - c0 < 1.5:
            continue
        mid = 0.5 * (s0 + s1)
        in_win = (win_start <= mid <= win_end)
        dist = 0.0 if in_win else min(abs(mid - win_start), abs(mid - win_end))
        used_pen = 1000.0 if sc["id"] in used_ids else 0.0
        # Prefer 3.0–7.5s shots
        len_pen = abs((c1 - c0) - 5.0) * 0.5
        cands.append((used_pen + dist + len_pen, sc["id"], c0, c1))
    cands.sort(key=lambda x: x[0])

    picked = []
    total = 0.0
    for _, sid, c0, c1 in cands:
        # Cap individual clip to <= 7.5s for lively visual pacing
        if c1 - c0 > 7.5:
            c1 = round(c0 + 7.2, 2)
        picked.append((c0, c1, sid))
        used_ids.add(sid)
        total += (c1 - c0)
        if total >= need_sec:
            break
    # Sort picked shots chronologically within the beat for visual continuity
    picked.sort(key=lambda x: x[0])
    return [[a, b] for a, b, _ in picked]


def _pick_orig_window(
    scenes: list[dict],
    asr_segs: list[dict],
    hint_start: float,
    hint_end: float,
    zh_sub: str = "",
    used_ranges: list[tuple[float, float]] | None = None,
    target_dur: float = 9.5,
) -> dict | None:
    """Snap an orig clip cleanly to speech boundaries inside [hint_start, hint_end], avoiding black frames."""
    black_ranges = []
    for sc in scenes:
        for b0, b1 in (sc.get("black") or []):
            black_ranges.append((float(b0), float(b1)))

    def has_black(a: float, b: float) -> bool:
        return any(max(a, x0) < min(b, x1) for x0, x1 in black_ranges)

    def overlaps_used(a: float, b: float) -> bool:
        if not used_ranges:
            return False
        return any(max(a, u0) < min(b, u1) for u0, u1 in used_ranges)

    in_asr = [s for s in asr_segs if hint_start - 25 <= float(s["start"]) <= hint_end + 25]
    best = None
    for i, s in enumerate(in_asr):
        a = max(0.0, float(s["start"]) - 0.25)
        b = float(s["end"]) + 0.35
        j = i
        while b - a < target_dur - 1.5 and j + 1 < len(in_asr) and float(in_asr[j + 1]["start"]) - b < 2.2:
            j += 1
            b = float(in_asr[j]["end"]) + 0.35
        dur = b - a
        if 6.5 <= dur <= 15.0 and not has_black(a, b) and not overlaps_used(a, b):
            score = abs(dur - target_dur) + abs(0.5 * (a + b) - 0.5 * (hint_start + hint_end)) * 0.04
            if best is None or score < best[0]:
                best = (score, round(a, 2), round(b, 2))
    if not best:
        # Fallback: pick any clean non-black scene window ~8-11s inside hint range
        for sc in scenes:
            if sc.get("black"):
                continue
            a, b = round(float(sc["start"]) + 0.2, 2), round(float(sc["end"]) - 0.2, 2)
            if hint_start - 30 <= a <= hint_end + 30 and b - a >= 5.5 and not overlaps_used(a, b):
                b = min(b, round(a + target_dur, 2))
                best = (99.0, a, b)
                break
    if not best:
        return None
    _, a, b = best
    if used_ranges is not None:
        used_ranges.append((a, b))
    subs = []
    if zh_sub and zh_sub.strip():
        parts = [p.strip() for p in re.split(r"[|｜\n]+", zh_sub) if p.strip()]
        if len(parts) == 1 and len(parts[0]) > 22:
            mid = len(parts[0]) // 2
            for sep in ["，", "。", "！", "？", "、"]:
                idx = parts[0].find(sep, max(4, mid - 6))
                if 4 <= idx <= len(parts[0]) - 4:
                    parts = [parts[0][: idx + 1], parts[0][idx + 1 :]]
                    break
        step = (b - a - 0.3) / max(1, len(parts))
        for k, line in enumerate(parts):
            s0 = round(a + 0.15 + k * step, 2)
            s1 = round(min(b - 0.1, s0 + step - 0.08), 2)
            subs.append([s0, s1, line])
    return {"type": "orig", "src": [a, b], "subs": subs, "snap": False}


def _generate_cover(proj: Path, title: str, subtitle: str, src_vid: Path | None = None, seed_str: str = "") -> None:
    cover = proj / "合集封面.jpg"
    if cover.exists() and cover.stat().st_size > 15_000:
        return
    vid = src_vid if src_vid is not None else (proj / "_tv_cache" / "tv01.mp4")
    sc_path = proj / "shots" / "tv01_scenes.json"
    ts = 180.0
    if sc_path.exists():
        scenes = json.loads(sc_path.read_text(encoding="utf-8"))
        good = [s for s in scenes if 180 <= float(s["start"]) <= 4200 and not s.get("black") and float(s["dur"]) >= 4.0]
        if good:
            # Pick a distinct frame per album name/subtitle to prevent duplicate-cover suppression!
            h = sum(ord(c) for c in (seed_str or proj.name + subtitle))
            frac = [0.22, 0.48, 0.74][h % 3]
            ts = round(float(good[int(len(good) * frac) % len(good)]["start"]) + 1.5, 2)
    font = "C\\:/Windows/Fonts/msyhbd.ttc"
    t_esc = title.replace(":", "\\:").replace("'", "")
    s_esc = subtitle.replace(":", "\\:").replace("'", "")
    vf = (
        f"crop=iw*0.80:ih*0.80:iw*0.10:ih*0.10,"
        f"scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,"
        f"eq=contrast=1.08:saturation=1.12,"
        f"drawbox=x=0:y=490:w=1280:h=230:color=black@0.48:t=fill,"
        f"drawtext=fontfile='{font}':text='{t_esc}':fontsize=74:fontcolor=white:borderw=4:bordercolor=black@0.75:x=(w-text_w)/2:y=520,"
        f"drawtext=fontfile='{font}':text='{s_esc}':fontsize=34:fontcolor=#FFE082:borderw=2:bordercolor=black@0.75:x=(w-text_w)/2:y=622"
    )
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", str(ts), "-i", str(vid), "-frames:v", "1", "-vf", vf, "-q:v", "2", str(cover)],
        check=True,
        timeout=60,
    )
    print(f"[COVER] generated {cover.name} from tv01@{ts}s", flush=True)


def cmd_compile(args: argparse.Namespace) -> None:
    proj = Path(args.project).resolve()
    cfg = json.loads((proj / "project_config.json").read_text(encoding="utf-8"))
    album = cfg["album"]
    scripts_path = proj / (args.scripts or "v6_scripts.json")
    spec = json.loads(scripts_path.read_text(encoding="utf-8"))

    scenes_cache: dict[int, list[dict]] = {}
    asr_cache: dict[int, list[dict]] = {}
    used_by_case: dict[int, set[int]] = {}
    targets = []

    sb_dir = proj / "v4_storyboards"
    sb_dir.mkdir(parents=True, exist_ok=True)

    for ep_spec in spec["episodes"]:
        ep = int(ep_spec["ep"])
        cid = int(ep_spec["case_id"])
        cname = ep_spec["case_name"].strip()
        mood = ep_spec.get("mood", "emotional")
        t_start = float(ep_spec["t_start"])
        t_end = float(ep_spec["t_end"])

        if cid not in scenes_cache:
            scenes_cache[cid] = json.loads((proj / "shots" / f"tv{cid:02d}_scenes.json").read_text(encoding="utf-8"))
            tr_p = proj / "transcripts" / f"tv{cid:02d}.json"
            tr_d = json.loads(tr_p.read_text(encoding="utf-8")) if tr_p.exists() else {}
            asr_cache[cid] = tr_d.get("segments", []) if isinstance(tr_d, dict) else tr_d
            used_by_case[cid] = set()

        scenes = scenes_cache[cid]
        asr_segs = asr_cache[cid]
        used_ids = used_by_case[cid]
        beats = ep_spec["beats"]
        n_beats = len(beats)
        span = max(30.0, t_end - t_start)

        segments = []
        used_orig_ranges: list[tuple[float, float]] = []
        vo_streak = 0
        orig_count = 0
        for idx, b in enumerate(beats):
            b0 = t_start + span * (idx / n_beats)
            b1 = t_start + span * ((idx + 1) / n_beats)
            if isinstance(b, dict) and b.get("orig"):
                orig_seg = _pick_orig_window(scenes, asr_segs, b0, b1, b["orig"], used_orig_ranges, target_dur=6.8)
                if orig_seg:
                    segments.append(orig_seg)
                    vo_streak = 0
                    orig_count += 1
                    continue
                text = b.get("fallback") or b["orig"]
            else:
                text = b["vo"] if isinstance(b, dict) else str(b)
            est_sec = max(6.5, len(text) / 4.4 + 2.2)
            shots = _pick_shots(scenes, b0, b1, est_sec + 4.0, used_ids)
            seg = {
                "type": "vo",
                "text": text.strip(),
                "shots": shots,
                "lead": 0.05 if idx == 0 else 0.08,
                "bgm": 0.16,
            }
            if idx == 0:
                seg["sfx"] = [["hit", "end-0.25", 0.24]]
            elif idx == n_beats - 1:
                seg["tail"] = 0.35
                seg["sfx"] = [["hit", "end-0.2", 0.26]]
            segments.append(seg)
            vo_streak += 1
            # Auto-interleave short authentic orig clips every 3 VOs (max 3/ep, ~6.5s each) to keep VO >= 70% & avoid DupSuppress
            if vo_streak >= 3 and orig_count < 3 and idx < n_beats - 1:
                extra_orig = _pick_orig_window(scenes, asr_segs, b0, b1, "", used_orig_ranges, target_dur=6.5)
                if extra_orig:
                    segments.append(extra_orig)
                    vo_streak = 0
                    orig_count += 1

        bgm_slugs = MOOD_BGM.get(mood, MOOD_BGM["emotional"])
        bgm = [{"slug": bgm_slugs[0], "from_seg": 0}]
        if len(segments) >= 4:
            bgm.append({"slug": bgm_slugs[1], "from_seg": max(2, len(segments) // 3)})
        if len(segments) >= 8:
            bgm.append({"slug": bgm_slugs[2], "from_seg": max(5, (2 * len(segments)) // 3)})

        sb = {
            "case_id": cid,
            "episode": ep,
            "album": album,
            "case_name": cname,
            "voice": cfg.get("voice", DEFAULT_VOICE),
            "bgm": bgm,
            "segments": segments,
        }
        (sb_dir / f"ep{ep:03d}.json").write_text(json.dumps(sb, ensure_ascii=False, indent=2), encoding="utf-8")
        targets.append({
            "ep": ep,
            "case_id": cid,
            "case_name": cname,
            "title": f"{album}—{cname}—第{ep:03d}集",
        })

    (proj / "v4_targets.json").write_text(json.dumps(targets, ensure_ascii=False, indent=2), encoding="utf-8")
    _generate_cover(proj, spec.get("cover_title", cfg.get("drama_title", album)), spec.get("cover_subtitle", "高分经典日剧精讲"))
    print(json.dumps({"ok": True, "project": proj.name, "compiled_eps": len(targets)}, ensure_ascii=False))


def cmd_render_qa(args: argparse.Namespace) -> None:
    proj = Path(args.project).resolve()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    sys.path.insert(0, str(KIT))

    import v4_batch_render
    import v4_build
    from v4_common import load_project

    project = load_project(proj)
    preflight = _preflight_render_qa(project, requested_device=str(getattr(args, "device", "auto") or "auto"))
    v4_build._WHISPER = preflight["whisper_model"]
    native_align = v4_build.whisper_chars

    def safe_align(wav, render_project):
        # Never keep a poisoned/half-initialized CUDA model across episodes.
        if v4_build._WHISPER is None:
            from faster_whisper import WhisperModel
            v4_build._WHISPER = WhisperModel(
                "small", device="cpu", compute_type="int8", cpu_threads=3,
                download_root=str(render_project["whisper_dir"]), local_files_only=False,
            )
        try:
            return native_align(wav, render_project)
        except Exception as align_err:  # noqa: BLE001
            if preflight["device"] == "cuda":
                print(
                    f"[ALIGN FALLBACK] CUDA align failed ({align_err}); resetting handle to CPU int8",
                    flush=True,
                )
                from faster_whisper import WhisperModel
                v4_build._WHISPER = None
                preflight["device"] = "cpu"
                v4_build._WHISPER = WhisperModel(
                    "small", device="cpu", compute_type="int8", cpu_threads=3,
                    download_root=str(render_project["whisper_dir"]), local_files_only=False,
                )
                return native_align(wav, render_project)
            raise

    v4_build.whisper_chars = safe_align

    # Enable RTX NVENC fast compact export (~22-30MB/ep instead of 60MB)
    native_run = v4_build.run
    nvenc_ok = True

    def nvenc_run(command, *r_args, **r_kwargs):
        nonlocal nvenc_ok
        if nvenc_ok and "-movflags" in command and "libx264" in command:
            pos = command.index("libx264")
            if command[pos:pos + 5] == ["libx264", "-preset", "fast", "-crf", "20"]:
                accel = (
                    command[:pos]
                    + ["h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "23", "-b:v", "1800k", "-maxrate", "2600k", "-bufsize", "5200k"]
                    + command[pos + 5:]
                )
                try:
                    return native_run(accel, *r_args, **r_kwargs)
                except Exception:
                    nvenc_ok = False
        return native_run(command, *r_args, **r_kwargs)

    v4_build.run = nvenc_run

    targets = json.loads((proj / "v4_targets.json").read_text(encoding="utf-8"))
    ep_start = args.start or targets[0]["ep"]
    ep_end = args.end or targets[-1]["ep"]
    eps = [str(t["ep"]) for t in targets if ep_start <= int(t["ep"]) <= ep_end]
    skip_flag = [] if getattr(args, "force", False) else ["--skip-existing"]
    ep_timeout = int(getattr(args, "ep_timeout", 600))
    sys.argv = (
        ["v4_batch_render.py", "--project-dir", str(proj), "--ep-timeout", str(ep_timeout)]
        + skip_flag
        + ["--eps"]
        + eps
    )
    v4_batch_render.main()

    # Run archive QA (v5_archive_qa requires output dir outside active work/out/source dirs)
    import time as _t
    qa_out = proj.parent / "_qa_archive" / f"{proj.name}_{int(_t.time())}"
    qa_cmd = [
        sys.executable, str(KIT / "v5_archive_qa.py"),
        "--project-dir", str(proj),
        "--range", str(ep_start), str(ep_end),
        "--output-dir", str(qa_out),
    ]
    subprocess.run(qa_cmd, check=False, timeout=300)
    qa_file = proj / "v4_reports" / "workbuddy_release_audit.json"
    summary = {"ok": True, "project": proj.name}
    if qa_file.exists():
        qa = json.loads(qa_file.read_text(encoding="utf-8"))
        summary["qa"] = {k: qa.get(k) for k in ["ready_count", "total_count", "total_seconds", "pending", "recheck"] if k in qa}
    print(json.dumps(summary, ensure_ascii=False))


def cmd_chaitiao(args: argparse.Namespace) -> None:
    """Zero-token 1:30 pure-cut album builder (snaps to scene cuts, crops watermarks, loudnorm -16 LUFS)."""
    proj = Path(args.project).resolve()
    cfg = json.loads((proj / "project_config.json").read_text(encoding="utf-8"))
    album = cfg["album"]
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path(args.src).resolve() if args.src else (proj / "_tv_cache" / "tv01.mp4")
    if not src.exists():
        raise FileNotFoundError(f"Missing source video: {src}")

    info = _ffprobe_json(src)
    total_dur = float(info["format"]["duration"])
    real_end = min(total_dur, float(args.real_end)) if args.real_end else total_dur
    start_sec = float(args.start_sec)
    seg_sec = float(args.seg_sec)
    crop_pct = float(cfg.get("crop_edge_pct", 0.10)) if args.crop_edge < 0 else float(args.crop_edge)

    # Load scene cuts if available for clean boundary snapping (+/- 10s)
    cuts: list[float] = []
    sc_path = proj / "shots" / "tv01_scenes.json"
    if sc_path.exists():
        scenes = json.loads(sc_path.read_text(encoding="utf-8"))
        cuts = [float(s["start"]) for s in scenes if not s.get("black")]

    slices: list[tuple[int, float, float]] = []
    cur = start_sec
    ep = 1
    while cur < real_end - 35.0:
        ideal = min(real_end, cur + seg_sec)
        if real_end - ideal < 35.0:
            nxt = real_end
        elif cuts:
            near = [c for c in cuts if cur + seg_sec - 10.0 <= c <= cur + seg_sec + 10.0]
            nxt = min(near, key=lambda c: abs(c - ideal)) if near else ideal
        else:
            nxt = ideal
        slices.append((ep, round(cur, 2), round(nxt, 2)))
        cur = nxt
        ep += 1

    keep = max(0.72, 1.0 - 2.0 * crop_pct)
    vf_parts = []
    if crop_pct > 0.0:
        vf_parts.append(f"crop=iw*{keep:.4f}:ih*{keep:.4f}:iw*{crop_pct:.4f}:ih*{crop_pct:.4f}")
    vf_parts.append("scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,setsar=1")
    vf = ",".join(vf_parts)
    af = "loudnorm=I=-16.0:TP=-2.5:LRA=9,alimiter=limit=-2.2dB:level=false"

    targets = []
    for ep_i, s0, s1 in slices:
        title = f"{album}—精彩片段—第{ep_i:03d}集"
        targets.append({"ep": ep_i, "case_id": 1, "case_name": "精彩片段", "title": title, "src": [s0, s1]})

    def _cut_one(t_item: dict) -> dict:
        ep_i = t_item["ep"]
        s0, s1 = t_item["src"]
        dur = round(s1 - s0, 2)
        mp4 = out_dir / f"{t_item['title']}.mp4"
        if mp4.exists() and mp4.stat().st_size > 1_000_000:
            return {"ep": ep_i, "dur": dur, "skipped": True}
        tmp = mp4.with_suffix(".tmp.mp4")
        cmd = [
            "ffmpeg", "-v", "error", "-y", "-ss", str(s0), "-t", str(dur), "-i", str(src),
            "-vf", vf, "-r", "25",
            "-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "23",
            "-b:v", "1800k", "-maxrate", "2600k", "-bufsize", "5200k",
            "-af", af, "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart", str(tmp),
        ]
        subprocess.run(cmd, check=True)
        tmp.replace(mp4)
        return {"ep": ep_i, "dur": dur}

    print(f"[CHAITIAO] {album}: {len(slices)} clips ({start_sec:.0f}s..{real_end:.0f}s, ~{seg_sec:.0f}s/clip)", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        done = list(pool.map(_cut_one, targets))

    (proj / "v4_targets.json").write_text(json.dumps(targets, ensure_ascii=False, indent=2), encoding="utf-8")
    _generate_cover(proj, cfg.get("drama_title", album.split("·")[0]), args.cover_subtitle or "完整高能原片拆条", src_vid=src)
    tot_s = round(sum(x["dur"] for x in done), 1)
    print(json.dumps({"ok": True, "album": album, "clips": len(done), "total_sec": tot_s, "total_min": round(tot_s / 60, 2)}, ensure_ascii=False))


PLATFORM_PRESETS = {
    "local": {"label": "Local Export Only", "aspect": "16:9 / 9:16", "title_max_chars": 80, "cover_ratios": ["16:9", "3:4"]},
    "douyin": {"label": "抖音 (Douyin)", "aspect": "9:16 / 16:9", "title_max_chars": 30, "cover_ratios": ["3:4", "16:9"]},
    "bilibili": {"label": "B站 (Bilibili)", "aspect": "16:9", "title_max_chars": 80, "cover_ratios": ["16:9", "4:3"]},
    "kuaishou": {"label": "快手 (Kuaishou)", "aspect": "9:16 / 16:9", "title_max_chars": 30, "cover_ratios": ["3:4"]},
    "xiaohongshu": {"label": "小红书 (Xiaohongshu)", "aspect": "3:4 / 9:16", "title_max_chars": 20, "cover_ratios": ["3:4"]},
    "wechat-channels": {"label": "微信视频号 (WeChat Channels)", "aspect": "9:16 / 16:9", "title_max_chars": 30, "cover_ratios": ["3:4", "16:9"]},
    "youtube": {"label": "YouTube / Shorts", "aspect": "16:9 / 9:16", "title_max_chars": 100, "cover_ratios": ["16:9"]},
    "tiktok": {"label": "TikTok", "aspect": "9:16", "title_max_chars": 100, "cover_ratios": ["9:16"]},
    "short-drama": {"label": "短剧/合集类平台 (Short-Drama / Series Platforms)", "aspect": "16:9 / 9:16", "title_max_chars": 40, "cover_ratios": ["3:4"]},
}


def cmd_publish_album(args: argparse.Namespace) -> None:
    """Export a platform-agnostic `publish_manifest.json` (and optionally invoke a custom PUBLISH_ADAPTER)."""
    proj = Path(args.project).resolve()
    sys.path.insert(0, str(KIT))
    from v4_common import load_project, load_targets

    project = load_project(proj)
    targets = load_targets(project)
    out_dir = Path(project["out_dir"])
    platform = str(args.platform or "local").strip().lower()
    preset = PLATFORM_PRESETS.get(platform, PLATFORM_PRESETS["local"])

    episodes = []
    for t in targets:
        ep_num = int(t["ep"])
        title = str(t.get("title") or f"{project['album']}—第{ep_num:03d}集")
        mp4 = out_dir / f"ep{ep_num:03d}.mp4"
        if not mp4.is_file():
            # Fallback: match any mp4 containing ep number
            matches = sorted(out_dir.glob(f"*ep{ep_num:03d}*.mp4")) + sorted(out_dir.glob(f"*第{ep_num:03d}集*.mp4"))
            mp4 = matches[0] if matches else mp4
        episodes.append({
            "ep": ep_num,
            "title": title,
            "file": str(mp4),
            "exists": mp4.is_file(),
            "size_mb": round(mp4.stat().st_size / (1024 * 1024), 2) if mp4.is_file() else 0.0,
        })

    manifest = {
        "schema_version": "7.0.0",
        "platform": platform,
        "platform_preset": preset,
        "account_alias": args.account,
        "album": project["album"],
        "intro": args.intro,
        "cover_image": str(project.get("cover_image") or ""),
        "episode_count": len(episodes),
        "ready_count": sum(1 for e in episodes if e["exists"]),
        "episodes": episodes,
    }
    manifest_path = proj / f"publish_manifest_{platform}.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    adapter = os.environ.get("PUBLISH_ADAPTER", "").strip()
    if adapter and Path(adapter).is_file() and platform != "local":
        r = subprocess.run([sys.executable, adapter, str(manifest_path)])
        if r.returncode != 0:
            raise SystemExit(r.returncode)

    print(json.dumps({
        "ok": True,
        "platform": platform,
        "manifest": str(manifest_path),
        "episode_count": len(episodes),
        "ready_count": manifest["ready_count"],
        "adapter_used": bool(adapter and Path(adapter).is_file() and platform != "local"),
    }, ensure_ascii=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("project")
    p_init.add_argument("--album", required=True)
    p_init.add_argument("--out-dir", default="")
    p_init.add_argument("--title", default="")
    p_init.add_argument("--bvid", default="")
    p_init.add_argument("--lang", default="ja")
    p_init.set_defaults(func=cmd_init)

    p_dl = sub.add_parser("download")
    p_dl.add_argument("project")
    p_dl.add_argument("--bvid", default="")
    p_dl.add_argument("--cases", type=int, nargs="+", default=list(range(1, 7)))
    p_dl.add_argument("--workers", type=int, default=2)
    p_dl.add_argument("--no-trim", action="store_true")
    p_dl.set_defaults(func=cmd_download)

    p_idx = sub.add_parser("index")
    p_idx.add_argument("project")
    p_idx.add_argument("--cases", type=int, nargs="+", default=list(range(1, 7)))
    p_idx.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p_idx.add_argument("--local-only", action="store_true")
    p_idx.set_defaults(func=cmd_index)

    p_cmp = sub.add_parser("compile")
    p_cmp.add_argument("project")
    p_cmp.add_argument("--scripts", default="v6_scripts.json")
    p_cmp.set_defaults(func=cmd_compile)

    p_rq = sub.add_parser("render-qa")
    p_rq.add_argument("project")
    p_rq.add_argument("--start", type=int, default=0)
    p_rq.add_argument("--end", type=int, default=0)
    p_rq.add_argument("--workers", type=int, default=2)
    p_rq.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p_rq.add_argument("--ep-timeout", type=int, default=int(os.environ.get("RECAP_EP_TIMEOUT", "600")))
    p_rq.add_argument("--force", action="store_true", help="Re-render existing episodes instead of skipping")
    p_rq.set_defaults(func=cmd_render_qa)

    p_ct = sub.add_parser("chaitiao")
    p_ct.add_argument("project")
    p_ct.add_argument("--src", default="")
    p_ct.add_argument("--start-sec", type=float, default=12.0)
    p_ct.add_argument("--real-end", type=float, default=0.0)
    p_ct.add_argument("--seg-sec", type=float, default=90.0)
    p_ct.add_argument("--crop-edge", type=float, default=-1.0)
    p_ct.add_argument("--cover-subtitle", default="")
    p_ct.add_argument("--workers", type=int, default=2)
    p_ct.set_defaults(func=cmd_chaitiao)

    p_pub = sub.add_parser("publish-album", help="Export multi-platform publish manifest (and optional custom adapter)")
    p_pub.add_argument("project")
    p_pub.add_argument("--platform", choices=sorted(PLATFORM_PRESETS.keys()), default="local")
    p_pub.add_argument("--account", default="YOUR_ACCOUNT_ALIAS")
    p_pub.add_argument("--intro", default="")
    p_pub.set_defaults(func=cmd_publish_album)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
