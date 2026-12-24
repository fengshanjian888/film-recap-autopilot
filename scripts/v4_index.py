"""通用 V4 单集镜头切点与语音重叠率索引器。

用法：python v4_index.py --project-dir <PROJ> --case <CID> [--thr 5.0]
输出：<project_dir>/shots/tvNN_scenes.json
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_common  # noqa: E402


def scan_video(mp4: Path, thr: float = 5.0, *, cuda_scan: bool = False) -> tuple[list[float], list[tuple[float, float]]]:
    decode = ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"] if cuda_scan else []
    scale = "scale_cuda=320:-2,hwdownload,format=nv12" if cuda_scan else "scale=320:-2"
    r = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-xerror", *decode, "-i", str(mp4), "-an",
         "-vf", f"{scale},scdet=threshold=4,blackdetect=d=0.4:pix_th=0.10:pic_th=0.99", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if r.returncode and cuda_scan:
        print(f"{mp4.name}: CUDA 索引失败，改用 CPU", file=sys.stderr, flush=True)
        return scan_video(mp4, thr)
    if r.returncode:
        raise RuntimeError(f"无法完成源片索引 {mp4.name}: {r.stderr[-400:]}")
    pts = []
    for m in re.finditer(r"lavfi\.scd\.score:\s*([\d.]+),\s*lavfi\.scd\.time:\s*([\d.]+)", r.stderr):
        sc, t = float(m.group(1)), float(m.group(2))
        if sc >= thr:
            pts.append(round(t, 3))
    out = []
    for t in sorted(pts):
        if not out or t - out[-1] > 0.4:
            out.append(t)
    black = [(float(a), float(b)) for a, b in re.findall(
        r"black_start:([\d.]+) black_end:([\d.]+)", r.stderr,
    ) if float(b) > float(a)]
    return out, black


def probe_dur(mp4: Path) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(mp4)],
        capture_output=True, text=True, check=True,
    )
    return float(r.stdout.strip())


def index_one(proj: dict, cid: int, thr: float = 5.0, *, cuda_scan: bool = False) -> Path:
    pdir = proj["project_dir"]
    mp4 = pdir / "_tv_cache" / f"tv{cid:02d}.mp4"
    tr_p = pdir / "transcripts" / f"tv{cid:02d}.json"
    segs = []
    dur = 0.0
    if tr_p.is_file():
        tr = json.loads(tr_p.read_text(encoding="utf-8"))
        dur = float(tr.get("duration") or 0.0)
        segs = tr.get("segments", [])
    if dur <= 0:
        dur = probe_dur(mp4)
    cuts, blacks = scan_video(mp4, thr=thr, cuda_scan=cuda_scan)
    bounds = [0.0] + cuts + [dur]
    scenes = []
    for a, b in zip(bounds, bounds[1:]):
        if b - a < 0.2:
            continue
        ov = 0.0
        lines = []
        for s in segs:
            o = max(0.0, min(b, s["end"]) - max(a, s["start"]))
            if o > 0:
                ov += o
                lines.append(s["text"][:60])
        scenes.append({
            "id": len(scenes),
            "start": round(a, 3),
            "end": round(b, 3),
            "dur": round(b - a, 3),
            "speech": round(min(1.0, ov / (b - a)), 3),
            "lines": lines[:3],
        })
        spans = [[round(max(a, lo), 3), round(min(b, hi), 3)] for lo, hi in blacks if max(a, lo) < min(b, hi)]
        if spans:
            scenes[-1]["black"] = spans
    shots_dir = pdir / "shots"
    shots_dir.mkdir(exist_ok=True)
    out = shots_dir / f"tv{cid:02d}_scenes.json"
    out.write_text(json.dumps(scenes, ensure_ascii=False, indent=1), encoding="utf-8")
    quiet = sum(1 for s in scenes if s["speech"] < 0.2)
    print(f"tv{cid:02d}: {len(cuts)} cuts -> {len(scenes)} scenes, quiet(<0.2)={quiet}, source black={len(blacks)}, saved {out.name}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", required=True)
    ap.add_argument("--case", type=int, required=True)
    ap.add_argument("--thr", type=float, default=5.0)
    ap.add_argument("--cuda-scan", action="store_true", help="优先用 NVIDIA 解码和缩放")
    args = ap.parse_args()
    proj = v4_common.load_project(args.project_dir)
    index_one(proj, args.case, args.thr, cuda_scan=args.cuda_scan)


if __name__ == "__main__":
    main()
