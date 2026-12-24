"""找出 VO 段镜头内部意外夹带的原片切点，并在 v4_work/epNNN/ 下导出听审音频与字幕时间轴。

用法：python v4_cutcheck.py --project-dir <PROJ> --ep <EP>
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", required=True)
    ap.add_argument("--ep", type=int, required=True)
    args = ap.parse_args()

    proj = v4_common.load_project(args.project_dir)
    work = proj["project_dir"] / "v4_work" / f"ep{args.ep:03d}"
    man = json.loads((work / "manifest.json").read_text(encoding="utf-8"))
    final = Path(man["file"])

    r = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(final), "-an", "-vf", "scale=320:-2,scdet=threshold=3", "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    cuts = [(float(t), float(s)) for s, t in re.findall(r"lavfi\.scd\.score:\s*([\d.]+),\s*lavfi\.scd\.time:\s*([\d.]+)", r.stderr)]
    issues = []
    for p in man["plan"]:
        if p["kind"] != "vo":
            continue
        t = p["t0"]
        for pc in p["pieces"]:
            d = pc[1] / 25.0
            inner = [(round(c, 2), round(s, 1)) for c, s in cuts if t + 0.18 < c < t + d - 0.18 and s >= 5.5]
            if inner:
                issues.append({"seg": p["i"], "piece_src": round(pc[0], 2), "out_t": round(t, 2), "dur": round(d, 2),
                               "inner_cuts": inner, "src_cut_at": [round(pc[0] + (c - t), 2) for c, _ in inner]})
            t += d
    print(json.dumps(issues, ensure_ascii=False, indent=1))
    mp3 = work / f"ep{args.ep:03d}.review.mp3"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(final), "-vn", "-ac", "1", "-b:a", "96k", str(mp3)], check=True)
    cue_txt = work / f"ep{args.ep:03d}.cues.txt"
    cue_txt.write_text(
        "\n".join(f"{c['start']:6.2f}-{c['end']:6.2f} [{'原声' if c['kind']=='orig' else '解说'}] {c['text']}" for c in man["cues"]),
        encoding="utf-8",
    )
    print("review audio:", mp3, "| cues:", cue_txt)


if __name__ == "__main__":
    main()
