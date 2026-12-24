"""通用 V4 老片暗景/淡黑镜头自动替换与重渲染修复器（复用 TTS 缓存）。

用法：
  python v4_fix_black.py --project-dir <PROJ> --wave 1
  python v4_fix_black.py --project-dir <PROJ> --eps 12 34
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_batch_render  # noqa: E402
import v4_build  # noqa: E402
import v4_common  # noqa: E402


def mean_luma(src: Path, t: float) -> float:
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(src), "-frames:v", "1",
         "-vf", "scale=64:36,format=gray", "-f", "rawvideo", "-"],
        capture_output=True,
    )
    return (sum(p.stdout) / len(p.stdout)) if p.stdout else 0.0


def fix_episode(proj: dict, ep: int) -> bool:
    from v5_resume import project_lock

    with project_lock(proj["project_dir"] / "v4_reports", f"ep{ep:03d}"):
        return fix_locked_episode(proj, ep)


def fix_locked_episode(proj: dict, ep: int) -> bool:
    from v5_media_review import excluded_overlap, load_exclusions

    pdir = proj["project_dir"]
    work = pdir / "v4_work" / f"ep{ep:03d}"
    qa_p, man_p = work / "qa.json", work / "manifest.json"
    sb_p = pdir / "v4_storyboards" / f"ep{ep:03d}.json"
    if not (qa_p.is_file() and man_p.is_file() and sb_p.is_file()):
        print(f"[SKIP] EP{ep:03d}: missing qa/manifest/storyboard")
        return False

    qa = json.loads(qa_p.read_text(encoding="utf-8"))
    blacks = [(float(a), float(b)) for a, b in qa.get("black", [])]
    if not blacks:
        print(f"[OK] EP{ep:03d}: no black segments")
        return True

    man = json.loads(man_p.read_text(encoding="utf-8"))
    sb = json.loads(sb_p.read_text(encoding="utf-8"))
    cid = int(sb["case_id"])
    exclusions = load_exclusions(proj, cid)
    src = pdir / "_tv_cache" / f"tv{cid:02d}.mp4"
    scenes = json.loads((pdir / "shots" / f"tv{cid:02d}_scenes.json").read_text(encoding="utf-8"))
    tv_dur = max(float(s["end"]) for s in scenes)

    bad_segs: dict[int, list[tuple[float, float]]] = {}
    for bs, be in blacks:
        for p in man["plan"]:
            if p["kind"] != "vo":
                continue
            t = p["t0"]
            for s0, nf, _ in p["pieces"]:
                d = nf / 25.0
                if not (t + d <= bs or t >= be):
                    bad_segs.setdefault(p["i"], []).append((s0, s0 + d))
                t += d

    if not bad_segs:
        print(f"[WARN] EP{ep:03d}: black segments only inside orig clips: {blacks}")
        return False

    changed = False
    for seg_i, bad_spans in bad_segs.items():
        seg = sb["segments"][seg_i]
        old_shots = seg.get("shots", [])
        kept = []
        anchor = old_shots[0][0] if old_shots else 100.0
        for w in old_shots:
            wa, wb = float(w[0]), float(w[1])
            hit = any(not (wb <= sa or wa >= sb_t) for sa, sb_t in bad_spans)
            if (not hit and not excluded_overlap(wa, wb, exclusions)
                    and min(mean_luma(src, wa + 0.3), mean_luma(src, (wa + wb) * 0.5), mean_luma(src, max(wa, wb - 0.3))) >= 24.0):
                kept.append(w)
                continue
            anchor = (wa + wb) * 0.5

        need = max(sum(float(w[1]) - float(w[0]) for w in old_shots), 7.5)
        avail = sum(float(w[1]) - float(w[0]) for w in kept)
        cands = [sc for sc in scenes if (sc["end"] - sc["start"]) >= 2.2 and 60.0 <= sc["start"] <= tv_dur - 45.0]
        cands.sort(key=lambda sc: abs(((sc["start"] + sc["end"]) * 0.5) - anchor))
        for sc in cands:
            if avail >= need:
                break
            sa = round(float(sc["start"]) + 0.25, 2)
            sb_t = round(min(float(sc["end"]) - 0.25, sa + 5.5), 2)
            if excluded_overlap(sa, sb_t, exclusions):
                continue
            if sb_t - sa < 1.8 or any(not (sb_t <= k[0] or sa >= k[1]) for k in kept) or any(not (sb_t <= b0 or sa >= b1) for b0, b1 in bad_spans):
                continue
            if min(mean_luma(src, sa + 0.2), mean_luma(src, (sa + sb_t) * 0.5), mean_luma(src, sb_t - 0.2)) < 28.0:
                continue
            kept.append([sa, sb_t])
            avail += (sb_t - sa)
        if kept and kept != old_shots:
            seg["shots"] = kept
            changed = True

    if not changed:
        return False

    print(f"[REBUILD] EP{ep:03d} replacing dark shots in segs {sorted(bad_segs)}...", flush=True)
    new_qa = rebuild_with_prior_cuts(proj, sb_p, sb, work, Path(man["file"]))
    new_qa["ep"] = ep
    if new_qa["pass"]:
        v4_batch_render.cleanup_heavy(work)
    print(f"  -> {'PASS' if new_qa['pass'] else 'FAIL'} | black={len(new_qa['black'])} sil={len(new_qa['silences_gt08'])} LUFS={new_qa['LUFS']}", flush=True)
    return bool(new_qa["pass"])


def rebuild_with_prior_cuts(proj: dict, sb_path: Path, storyboard: dict, work: Path, old_movie: Path) -> dict:
    from v5_resume import save_json

    previous = work.with_name(f".{work.name}.{uuid4().hex}.previous")
    previous_board = previous / "storyboard_before_repair.json"
    old_movie_id = v4_build.media_identity(old_movie)
    original_board_id = v4_build.media_identity(sb_path)
    work.rename(previous)
    written_board_id = original_board_id
    try:
        shutil.copy2(sb_path, previous_board)
        save_json(sb_path, storyboard)
        written_board_id = v4_build.media_identity(sb_path)
        manifest = v4_build.build(proj, sb_path, reuse_cuts_from=previous)
        qa = v4_batch_render.qa_check(Path(manifest["file"]), work, manifest)
    except BaseException:
        try:
            if (old_movie_id is not None and v4_build.media_identity(old_movie) == old_movie_id
                    and written_board_id is not None and v4_build.media_identity(sb_path) == written_board_id):
                if work.exists():
                    shutil.rmtree(work)
                if previous_board.is_file():
                    previous_board.replace(sb_path)
                previous.rename(work)
        finally:
            if previous.is_dir():
                print(f"[V5 RECOVERY] 原分镜与质检保留在 {previous}", flush=True)
        raise
    shutil.rmtree(previous, ignore_errors=True)
    return qa


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", required=True)
    ap.add_argument("--wave", type=int)
    ap.add_argument("--eps", nargs="*", type=int, default=[])
    args = ap.parse_args()

    proj = v4_common.load_project(args.project_dir)
    eps = list(args.eps)
    if args.wave:
        rp = proj["project_dir"] / "v4_reports" / f"wave{args.wave}_qa.json"
        data = json.loads(rp.read_text(encoding="utf-8"))
        eps = [int(x["ep"]) for x in data.get("items", []) if not x.get("pass") and x.get("black")]
    print(f"Target dark-shot fix eps: {eps}", flush=True)
    ok = 0
    for ep in eps:
        try:
            ok += bool(fix_episode(proj, ep))
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"[FAIL] EP{ep:03d}: {exc}", flush=True)
    print(f"Fixed {ok}/{len(eps)} episodes.", flush=True)
    if ok != len(eps):
        sys.exit(1)


if __name__ == "__main__":
    main()
