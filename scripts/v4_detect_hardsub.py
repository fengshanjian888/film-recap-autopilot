"""V4 硬字幕与固定水印/台标自动检测器（基于 RapidOCR + OpenCV）。

用途：
  当海外剧片源带有烧录硬字幕（中文/英文）或右上/左上角固定台标文字时，
  抽帧自动扫描定位区域，生成左右对比预览图 `hardsub_preview.jpg` 与
  `hardsub_cleanup.json`，经人工确认后接入 `project_config.json` 即可在 V4 渲染时自动擦除。

用法：
  python v4_detect_hardsub.py --project-dir <PROJ> [--video _tv_cache/tv01.mp4] [--samples 18] [--apply]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_common  # noqa: E402
import v4_region_filters  # noqa: E402


def norm_text(s: str) -> str:
    return "".join(c.lower() for c in unicodedata.normalize("NFKC", s) if c.isalnum())


def probe_video(video: Path) -> tuple[int, int, float]:
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,duration:format=duration", "-of", "json", str(video)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
    )
    obj = json.loads(p.stdout)
    st = obj["streams"][0]
    dur = st.get("duration")
    dur = float(dur if dur not in (None, "N/A") else obj["format"]["duration"])
    return int(st["width"]), int(st["height"]), dur


def grab_frame(video: Path, t: float, w: int, h: int) -> np.ndarray:
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video),
         "-frames:v", "1", "-an", "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1"],
        capture_output=True, check=True,
    )
    if len(p.stdout) != w * h * 3:
        raise RuntimeError(f"Frame size mismatch at {t:.2f}s")
    return np.frombuffer(p.stdout, dtype=np.uint8).reshape(h, w, 3).copy()


def detect_bottom_bar_depth(img: np.ndarray) -> int:
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    dark = (gray[:, int(w * 0.05): int(w * 0.95)] <= 24).mean(axis=1)
    side = np.hstack([gray[:, int(w * 0.04): int(w * 0.13)], gray[:, int(w * 0.87): int(w * 0.96)]])
    ok = (dark >= 0.70) & ((side <= 24).mean(axis=1) >= 0.96)
    bad, boundary = 0, h
    for y in range(h - 1, int(h * 0.68) - 1, -1):
        if ok[y]:
            bad = 0
            boundary = y
        else:
            bad += 1
            if bad > max(3, round(h * 0.009)):
                break
    depth = h - boundary
    if depth < max(12, h * 0.022) or depth > h * 0.27 or (gray[int(h * 0.35): int(h * 0.65)] > 35).mean() < 0.17:
        return 0
    return int(depth)


def make_ocr():
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR()

    def recognize(img: np.ndarray):
        res, _ = engine(img)
        return res or []

    return recognize


def scan_video(video: Path, n_samples: int = 18) -> dict:
    w, h, dur = probe_video(video)
    ocr = make_ocr()
    ts_list = [float(t) for t in np.linspace(dur * 0.08, dur * 0.92, n_samples)]

    bottom_hits: list[tuple[int, list[int], str]] = []
    upper_hits: list[tuple[int, list[int], str]] = []
    bar_depths: list[int] = []
    sample_frames: list[tuple[float, np.ndarray]] = []

    for idx, t in enumerate(ts_list):
        img = grab_frame(video, t, w, h)
        bar_depths.append(detect_bottom_bar_depth(img))
        if idx in (n_samples // 4, n_samples // 2, (3 * n_samples) // 4):
            sample_frames.append((t, img))

        # 扫描下半屏（硬字幕区）
        top_b = round(h * 0.58)
        crop_b = img[top_b:]
        for quad, word, score in ocr(crop_b):
            s = norm_text(word)
            if float(score) < 0.60 or len(s) < 3:
                continue
            xs = [p[0] for p in quad]
            ys = [p[1] + top_b for p in quad]
            x1, y1, x2, y2 = map(round, (min(xs), min(ys), max(xs), max(ys)))
            if w * 0.04 < (x2 - x1) < w * 0.96 and h * 0.015 < (y2 - y1) < h * 0.16:
                if abs((x1 + x2) / 2 - w / 2) < w * 0.34:
                    bottom_hits.append((idx, [x1, y1, x2, y2], word))

        # 扫描上 26%（台标/水印/固定标题区）
        crop_u = img[: round(h * 0.26)]
        for quad, word, score in ocr(crop_u):
            s = norm_text(word)
            if float(score) < 0.65 or len(s) < 2:
                continue
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            x1, y1, x2, y2 = map(round, (min(xs), min(ys), max(xs), max(ys)))
            if (x2 - x1) < w * 0.85 and (y2 - y1) < h * 0.14:
                upper_hits.append((idx, [x1, y1, x2, y2], word))

    # 聚合底部硬字幕区域
    bottom_cfg = {"mode": "none"}
    if bottom_hits:
        tol = h * 0.06
        anchor = max(
            bottom_hits,
            key=lambda p: len({i for i, b, _ in bottom_hits if abs((b[1] + b[3]) / 2 - (p[1][1] + p[1][3]) / 2) <= tol}),
        )
        cy = (anchor[1][1] + anchor[1][3]) / 2
        sel = [(i, b, txt) for i, b, txt in bottom_hits if abs((b[1] + b[3]) / 2 - cy) <= tol]
        support = len({i for i, _, _ in sel})
        distinct = len({norm_text(txt) for _, _, txt in sel})
        if support >= max(3, n_samples // 5) and distinct >= 2:
            x1 = max(2, min(b[0] for _, b, _ in sel) - round(w * 0.02))
            x2 = min(w - 2, max(b[2] for _, b, _ in sel) + round(w * 0.02))
            y1 = max(2, min(b[1] for _, b, _ in sel) - round(h * 0.015))
            y2 = min(h - 2, max(b[3] for _, b, _ in sel) + round(h * 0.015))
            med_bar = int(np.median(bar_depths))
            mode = "black_bar" if (med_bar > 0 and y1 >= h - med_bar - 4) else "delogo"
            bottom_cfg = {
                "mode": mode,
                "box": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
                "support_frames": support,
                "distinct_texts": distinct,
            }

    # 聚合顶部重复出现的固定水印/台标（在 >=40% 帧的相近位置稳定出现）
    upper_cfgs: list[dict] = []
    used = [False] * len(upper_hits)
    for i, (fi, bi, ti) in enumerate(upper_hits):
        if used[i]:
            continue
        cluster = [(fi, bi, ti)]
        used[i] = True
        cx, cy = (bi[0] + bi[2]) / 2, (bi[1] + bi[3]) / 2
        for j in range(i + 1, len(upper_hits)):
            if used[j]:
                continue
            fj, bj, tj = upper_hits[j]
            if abs((bj[0] + bj[2]) / 2 - cx) <= w * 0.06 and abs((bj[1] + bj[3]) / 2 - cy) <= h * 0.05:
                cluster.append((fj, bj, tj))
                used[j] = True
        sup = len({c[0] for c in cluster})
        if sup >= max(4, round(n_samples * 0.40)):
            x1 = max(2, min(c[1][0] for c in cluster) - 6)
            y1 = max(2, min(c[1][1] for c in cluster) - 6)
            x2 = min(w - 2, max(c[1][2] for c in cluster) + 6)
            y2 = min(h - 2, max(c[1][3] for c in cluster) + 6)
            upper_cfgs.append({
                "mode": "delogo",
                "box": [int(x1), int(y1), int(x2 - x1), int(y2 - y1)],
                "support_frames": sup,
                "sample_text": cluster[0][2],
            })

    has_any = (bottom_cfg["mode"] != "none") or bool(upper_cfgs)
    cfg = {
        "enabled": has_any,
        "source_video": video.name,
        "ref_size": [w, h],
        "samples": n_samples,
        "bottom": bottom_cfg,
        "upper": upper_cfgs,
    }
    return {"config": cfg, "frames": sample_frames, "size": (w, h)}


def save_preview(scan: dict, out_jpg: Path) -> None:
    cfg = scan["config"]
    w, h = scan["size"]
    frames = scan["frames"]
    if not frames:
        return
    rows = []
    for t, img in frames:
        left = img.copy()
        right = img.copy()
        all_regs = []
        if cfg["bottom"]["mode"] != "none":
            all_regs.append(("BOTTOM", cfg["bottom"]))
        for idx, u in enumerate(cfg["upper"], 1):
            all_regs.append((f"TOP{idx}", u))
        for tag, r in all_regs:
            x, y, bw, bh = r["box"]
            cv2.rectangle(left, (x, y), (x + bw, y + bh), (0, 220, 0), 2)
            cv2.putText(left, f"{tag}:{r['mode']}", (x, max(16, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            if r["mode"] == "black_bar":
                right[y: y + bh, x: x + bw] = 0
            else:
                mask = np.zeros((h, w), dtype=np.uint8)
                mask[y: y + bh, x: x + bw] = 255
                right = cv2.inpaint(right, mask, 5, cv2.INPAINT_TELEA)
        cv2.putText(left, f"ORIG @ {t:.1f}s", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(right, "CLEAN PREVIEW" if all_regs else "CLEAN (NO HARDSUB)", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        rows.append(np.hstack([left, right]))
    canvas = np.vstack(rows)
    if canvas.shape[1] > 1600:
        scale = 1600 / canvas.shape[1]
        canvas = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(out_jpg))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", required=True)
    ap.add_argument("--video", default="", help="Optional video path; defaults to _tv_cache/tv01.mp4")
    ap.add_argument("--samples", type=int, default=18)
    ap.add_argument("--apply", action="store_true", help="Write hardsub_cleanup into project_config.json if detected")
    args = ap.parse_args()

    proj = v4_common.load_project(args.project_dir)
    pdir = proj["project_dir"]
    if args.video:
        vid = Path(args.video)
        if not vid.is_absolute():
            vid = pdir / vid
    else:
        cands = sorted((pdir / "_tv_cache").glob("tv*.mp4"))
        if not cands:
            raise FileNotFoundError(f"No tv*.mp4 found in {pdir / '_tv_cache'}")
        vid = cands[0]

    print(f"[HARDSUB] Scanning {vid.name} ({args.samples} samples)...", flush=True)
    scan = scan_video(vid, args.samples)
    cfg = scan["config"]
    out_json = pdir / "hardsub_cleanup.json"
    out_jpg = pdir / "hardsub_preview.jpg"
    out_json.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    save_preview(scan, out_jpg)

    vfs = v4_region_filters.filters_for_cleanup(cfg, scan["size"])
    print(f"[HARDSUB] Saved {out_json.name} & {out_jpg.name}", flush=True)
    print(f"[HARDSUB] Detected={cfg['enabled']} | filters={vfs}", flush=True)

    if args.apply and cfg["enabled"]:
        cfg_path = pdir / "project_config.json"
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        raw["hardsub_cleanup"] = "hardsub_cleanup.json"
        cfg_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("[HARDSUB] Enabled hardsub_cleanup in project_config.json", flush=True)


if __name__ == "__main__":
    main()
