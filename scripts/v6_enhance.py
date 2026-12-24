"""V6.1 Enhance Toolkit — Zero-dependency helpers inspired by top open-source video-recap repos.

Subcommands:
  sidechain-mix  - Broadcast 3-layer FFmpeg mixer (VO + sidechain-ducked BGM + loudnorm -16 LUFS).
  demucs-prep    - Optional Demucs vocal-stem extractor to remove source BGM clash before `orig` cuts.
  pacing-report  - Deterministic pacing analyzer for any rendered MP4 (shot cuts, ASL, flash/hold flags).
  score-window   - FFmpeg signalstats brightness/contrast probe to avoid dark/blank/static shots.
  export-srt     - Export clean SRT (<=16 chars/line) from a compact `v6_scripts.json` episode draft.
  retention-lint - Pre-render retention & storytelling linter (hook, Zeigarnik loop, VO ratio, rhythm).
  jlcut-audio    - Crossfade two audio clips with an offset to craft smooth J-cut / L-cut audio bridges.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def _find_forge_media() -> str | None:
    repo_root = Path(__file__).resolve().parent.parent
    for cand in (
        os.environ.get("FORGE_MEDIA_BIN", "").strip(),
        str(repo_root / "rust" / "forge-media" / "target" / "release" / "forge-media.exe"),
        str(repo_root / "rust" / "forge-media" / "target" / "release" / "forge-media"),
        "forge-media.exe",
        "forge-media",
    ):
        if not cand:
            continue
        if Path(cand).is_file():
            return cand
        resolved = shutil.which(cand)
        if resolved:
            return resolved
    return None


_AI_CLICHES = (
    "值得注意的是",
    "众所周知",
    "让我们一起",
    "接下来让我们",
    "这一刻让人",
    "毫无疑问",
    "总而言之",
    "命运的齿轮",
    "令人唏嘘不已",
    "话不多说",
)


def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")


def cmd_sidechain_mix(args: argparse.Namespace) -> None:
    """Mix VO + BGM with FFmpeg sidechaincompress ducking and normalize to -16 LUFS / -1.5 dBTP."""
    vo = Path(args.vo).resolve()
    bgm = Path(args.bgm).resolve()
    out = Path(args.out).resolve()
    if not vo.is_file():
        raise FileNotFoundError(f"Missing VO audio: {vo}")
    if not bgm.is_file():
        raise FileNotFoundError(f"Missing BGM audio: {bgm}")

    bgm_vol = float(args.bgm_vol)
    ratio = float(args.ratio)
    threshold = float(args.threshold)
    attack = int(args.attack_ms)
    release = int(args.release_ms)
    target_lufs = float(args.lufs)

    # Sidechain compresses BGM whenever VO speaks, then mixes and applies loudnorm.
    fc = (
        f"[1:a]aloop=loop=-1:size=2e+09,volume={bgm_vol:.3f}[bgm_raw];"
        f"[0:a]asplit=2[vo_sc][vo_mix];"
        f"[bgm_raw][vo_sc]sidechaincompress="
        f"threshold={threshold:.4f}:ratio={ratio:.1f}:attack={attack}:release={release}:knee=4[bgm_ducked];"
        f"[vo_mix][bgm_ducked]amix=inputs=2:duration=first:dropout_transition=0,"
        f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11[aout]"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    r = _run([
        "ffmpeg", "-y", "-i", str(vo), "-i", str(bgm),
        "-filter_complex", fc,
        "-map", "[aout]", "-ar", "48000", "-ac", "2",
        str(out),
    ])
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-800:] + "\n")
        raise SystemExit(r.returncode)
    print(json.dumps({"ok": True, "out": str(out), "lufs_target": target_lufs, "sidechain_ratio": ratio}, ensure_ascii=False))


def cmd_demucs_prep(args: argparse.Namespace) -> None:
    """Optionally separate clean dialogue vocals from source clip via Demucs (prevents double-BGM clash)."""
    inp = Path(args.input).resolve()
    out_dir = Path(args.out_dir).resolve()
    if not inp.is_file():
        raise FileNotFoundError(f"Missing input media: {inp}")
    demucs_bin = shutil.which("demucs")
    if not demucs_bin:
        print(json.dumps({
            "ok": False,
            "reason": "demucs not installed",
            "install_hint": "pip install demucs",
        }, ensure_ascii=False))
        raise SystemExit(2)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [demucs_bin, "--two-stems=vocals", "-n", args.model, "-o", str(out_dir), str(inp)]
    r = _run(cmd)
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-800:] + "\n")
        raise SystemExit(r.returncode)
    vocals = list(out_dir.rglob("vocals.wav"))
    print(json.dumps({
        "ok": True,
        "model": args.model,
        "vocals": str(vocals[0]) if vocals else "",
    }, ensure_ascii=False))


def _ffprobe_duration(path: Path) -> float:
    r = _run([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=nw=1:nk=1", str(path),
    ])
    return float(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip() else 0.0


def cmd_pacing_report(args: argparse.Namespace) -> None:
    """Detect shot cuts and compute pacing diagnostics (Rust forge-media accelerated when available)."""
    vid = Path(args.video).resolve()
    if not vid.is_file():
        raise FileNotFoundError(f"Missing video: {vid}")
    thr = float(args.threshold)
    forge_bin = _find_forge_media()
    if forge_bin and not args.no_rust:
        # Map scene threshold (0..1, default 0.30) to ffmpeg scdet scale (~10..20).
        scdet_thr = max(6.0, min(30.0, round(thr * 40.0, 1)))
        rf = _run([forge_bin, "scan", str(vid), "--scdet-threshold", f"{scdet_thr:.1f}"])
        if rf.returncode == 0 and rf.stdout.strip():
            try:
                data = json.loads(rf.stdout)
                dur = float(data["info"]["duration_s"])
                cuts = [float(c) for c in data.get("scene_cuts", [])]
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                sys.stderr.write(f"[pacing-report] forge-media JSON fallback to ffmpeg: {exc}\n")
                data = None
            if data is not None:
                bounds = [0.0] + [c for c in cuts if 0.05 < c < dur - 0.05] + [dur]
                shot_durs = [round(bounds[i + 1] - bounds[i], 2) for i in range(len(bounds) - 1)]
                avg_len = round(sum(shot_durs) / len(shot_durs), 2) if shot_durs else 0.0
                flash_cuts = sum(1 for d in shot_durs if d < 0.6)
                long_holds = sum(1 for d in shot_durs if d > 5.5)
                flags = []
                if avg_len > 4.5:
                    flags.append("slow_pacing: avg shot length > 4.5s")
                if avg_len < 1.6 and dur > 30:
                    flags.append("overcut: avg shot length < 1.6s")
                if flash_cuts > 2:
                    flags.append(f"flash_frames: {flash_cuts} shots shorter than 0.6s")
                if long_holds > 0:
                    flags.append(f"long_holds: {long_holds} shots longer than 5.5s")
                if data.get("hidden_cut_candidates"):
                    flags.append(f"hidden_cuts: {len(data['hidden_cut_candidates'])} candidate(s) (<0.65s)")
                if data.get("dead_air_spans"):
                    flags.append(f"dead_air: {len(data['dead_air_spans'])} span(s) (<-85dB)")
                print(json.dumps({
                    "engine": "forge-media (rust)",
                    "video": str(vid),
                    "duration_sec": round(dur, 2),
                    "threshold": thr,
                    "scdet_threshold": scdet_thr,
                    "shot_count": len(shot_durs),
                    "avg_shot_sec": avg_len,
                    "min_shot_sec": min(shot_durs) if shot_durs else 0.0,
                    "max_shot_sec": max(shot_durs) if shot_durs else 0.0,
                    "flash_cuts_lt_0_6s": flash_cuts,
                    "long_holds_gt_5_5s": long_holds,
                    "cuts_per_min": round(len(shot_durs) / (dur / 60.0), 1) if dur > 0 else 0.0,
                    "integrated_lufs": data.get("loudness", {}).get("integrated_lufs"),
                    "true_peak_dbtp": data.get("loudness", {}).get("true_peak_dbtp"),
                    "black_count": len(data.get("black_spans", [])),
                    "freeze_count": len(data.get("freeze_spans", [])),
                    "dead_air_count": len(data.get("dead_air_spans", [])),
                    "hidden_cut_count": len(data.get("hidden_cut_candidates", [])),
                    "elapsed_s": data.get("elapsed_s"),
                    "flags": flags,
                }, ensure_ascii=False, indent=2))
                return

    dur = _ffprobe_duration(vid)
    r = _run([
        "ffmpeg", "-hide_banner", "-i", str(vid),
        "-vf", f"select='gt(scene,{thr:.3f})',showinfo",
        "-f", "null", "-",
    ])
    cuts = [float(m) for m in re.findall(r"pts_time:([0-9.]+)", r.stderr)]
    bounds = [0.0] + [c for c in cuts if 0.05 < c < dur - 0.05] + [dur]
    shot_durs = [round(bounds[i + 1] - bounds[i], 2) for i in range(len(bounds) - 1)]
    avg_len = round(sum(shot_durs) / len(shot_durs), 2) if shot_durs else 0.0
    flash_cuts = sum(1 for d in shot_durs if d < 0.6)
    long_holds = sum(1 for d in shot_durs if d > 5.5)
    flags = []
    if avg_len > 4.5:
        flags.append("slow_pacing: avg shot length > 4.5s")
    if avg_len < 1.6 and dur > 30:
        flags.append("overcut: avg shot length < 1.6s")
    if flash_cuts > 2:
        flags.append(f"flash_frames: {flash_cuts} shots shorter than 0.6s")
    if long_holds > 0:
        flags.append(f"long_holds: {long_holds} shots longer than 5.5s")
    print(json.dumps({
        "engine": "ffmpeg",
        "video": str(vid),
        "duration_sec": round(dur, 2),
        "threshold": thr,
        "shot_count": len(shot_durs),
        "avg_shot_sec": avg_len,
        "min_shot_sec": min(shot_durs) if shot_durs else 0.0,
        "max_shot_sec": max(shot_durs) if shot_durs else 0.0,
        "flash_cuts_lt_0_6s": flash_cuts,
        "long_holds_gt_5_5s": long_holds,
        "cuts_per_min": round(len(shot_durs) / (dur / 60.0), 1) if dur > 0 else 0.0,
        "flags": flags,
    }, ensure_ascii=False, indent=2))


def cmd_score_window(args: argparse.Namespace) -> None:
    """Probe average luma & saturation of a video window to filter out dark/blank/static frames."""
    vid = Path(args.video).resolve()
    if not vid.is_file():
        raise FileNotFoundError(f"Missing video: {vid}")
    start = float(args.start)
    dur = float(args.duration)
    r = _run([
        "ffmpeg", "-hide_banner", "-ss", f"{start:.2f}", "-t", f"{dur:.2f}", "-i", str(vid),
        "-vf", "fps=2,signalstats,metadata=print:file=-",
        "-f", "null", "-",
    ])
    yavg = [float(x) for x in re.findall(r"lavfi\.signalstats\.YAVG=([0-9.]+)", r.stdout + r.stderr)]
    satavg = [float(x) for x in re.findall(r"lavfi\.signalstats\.SATAVG=([0-9.]+)", r.stdout + r.stderr)]
    mean_y = round(sum(yavg) / len(yavg), 1) if yavg else 0.0
    mean_sat = round(sum(satavg) / len(satavg), 1) if satavg else 0.0
    usable = (mean_y >= 28.0) and (mean_y <= 235.0)
    print(json.dumps({
        "engine": "ffmpeg",
        "video": str(vid),
        "window": [start, round(start + dur, 2)],
        "samples": len(yavg),
        "yavg_mean": mean_y,
        "satavg_mean": mean_sat,
        "usable": usable,
        "note": "ok" if usable else "too_dark_or_washed_out",
    }, ensure_ascii=False))


def _fmt_srt_time(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    hh, rem = divmod(ms, 3_600_000)
    mm, rem = divmod(rem, 60_000)
    ss, ms = divmod(rem, 1000)
    return f"{hh:02d}:{mm:02d}:{ss:02d},{ms:03d}"


def _split_clauses(text: str, max_chars: int = 16) -> list[str]:
    clean = text.strip().lstrip("….，,、 ")
    parts = [p.strip() for p in re.split(r"[。！？；!?;，,]+", clean) if p.strip()]
    out: list[str] = []
    for p in parts:
        while len(p) > max_chars:
            out.append(p[:max_chars])
            p = p[max_chars:]
        if p:
            out.append(p)
    return out


def cmd_export_srt(args: argparse.Namespace) -> None:
    """Export an estimated SRT draft from one episode inside `v6_scripts.json` for JianYing/CapCut tweaks."""
    src = Path(args.scripts).resolve()
    data = json.loads(src.read_text(encoding="utf-8-sig"))
    ep_num = int(args.ep)
    eps = data.get("episodes", [])
    match = next((e for e in eps if int(e.get("ep", -1)) == ep_num), None)
    if not match:
        raise ValueError(f"Episode {ep_num} not found in {src}")

    cps = float(args.chars_per_sec)
    t = 0.0
    idx = 1
    lines: list[str] = []
    for beat in match.get("beats", []):
        if isinstance(beat, dict) and "orig" in beat:
            txt = str(beat["orig"]).strip()
            # Reserve 5 chars for the "[原声] " prefix so lines stay within max_chars.
            clauses = _split_clauses(txt, max(1, args.max_chars - 5))
            for c in clauses:
                d = max(1.2, len(c) / max(3.0, cps - 0.8))
                lines.append(f"{idx}\n{_fmt_srt_time(t)} --> {_fmt_srt_time(t + d)}\n[原声] {c}\n")
                t += d + 0.08
                idx += 1
        elif isinstance(beat, str):
            for c in _split_clauses(beat, args.max_chars):
                d = max(0.9, len(c) / cps)
                lines.append(f"{idx}\n{_fmt_srt_time(t)} --> {_fmt_srt_time(t + d)}\n{c}\n")
                t += d + 0.06
                idx += 1

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"ok": True, "ep": ep_num, "cues": idx - 1, "est_sec": round(t, 2), "out": str(out)}, ensure_ascii=False))


def cmd_retention_lint(args: argparse.Namespace) -> None:
    """Lint a `v6_scripts.json` episode before rendering using retention psychology heuristics."""
    src = Path(args.scripts).resolve()
    data = json.loads(src.read_text(encoding="utf-8-sig"))
    ep_num = int(args.ep)
    match = next((e for e in data.get("episodes", []) if int(e.get("ep", -1)) == ep_num), None)
    if not match:
        raise ValueError(f"Episode {ep_num} not found in {src}")

    beats = match.get("beats", [])
    vo_beats = [b.strip() for b in beats if isinstance(b, str) and b.strip()]
    orig_beats = [str(b.get("orig", "")).strip() for b in beats if isinstance(b, dict) and b.get("orig")]
    vo_chars = sum(len(b) for b in vo_beats)
    orig_chars = sum(len(b) for b in orig_beats)
    vo_ratio = round(vo_chars / max(1, vo_chars + orig_chars), 3)

    cps = float(args.chars_per_sec)
    est_sec = round((vo_chars / cps) + (orig_chars / max(3.0, cps - 0.8)), 1)

    issues: list[str] = []
    tips: list[str] = []

    if not beats or not isinstance(beats[0], str):
        issues.append("hook_not_vo: first beat should be a punchy Chinese VO hook (0-5s)")
    else:
        hook = beats[0].strip()
        if any(bad in hook for bad in ["大家好", "欢迎来到", "今天带大家看", "哈喽", "我是"]):
            issues.append("weak_hook_cliche: remove greeting cliché from the opening beat")
        if not re.search(r"[？?！!]|为何|为什么|竟然|万万|没想到|秘密|真相|反转|却|但", hook):
            tips.append("hook_tension: consider adding contrast, a question, or high-stakes conflict in beat 1")

    if vo_ratio < 0.70:
        issues.append(f"vo_ratio_low: {vo_ratio:.1%} < 70% originality threshold")
    if est_sec < 75.0:
        tips.append(f"short_episode: estimated {est_sec}s (< 75s recommended floor for mid-form recap)")

    if vo_beats:
        tail = vo_beats[-1]
        if not re.search(r"下一集|接下来|紧接着|谁能想到|究竟|答案|？|\?|却|而", tail):
            tips.append("open_loop: ending beat could add a stronger Zeigarnik open loop / cliffhanger")

    lens = [len(b) for b in vo_beats]
    if len(lens) >= 4 and (max(lens) - min(lens) < 12):
        tips.append("flat_rhythm: VO sentence lengths are very uniform; vary short punchy beats with deeper ones")

    seen_vo: set[str] = set()
    dups: list[str] = []
    cliches: list[str] = []
    for b in vo_beats:
        if len(b) >= 8 and b in seen_vo:
            dups.append(b)
        seen_vo.add(b)
        for pat in _AI_CLICHES:
            if pat in b and pat not in cliches:
                cliches.append(pat)
    if dups:
        issues.append(f"duplicate_vo: {len(dups)} repeated VO beat(s)")
    if cliches:
        tips.append(f"ai_cliches: consider replacing {'、'.join(cliches)}")

    print(json.dumps({
        "ep": ep_num,
        "vo_beats": len(vo_beats),
        "orig_beats": len(orig_beats),
        "vo_chars": vo_chars,
        "vo_ratio": vo_ratio,
        "est_duration_sec": est_sec,
        "duplicate_vo": dups,
        "ai_cliches": cliches,
        "pass": len(issues) == 0,
        "issues": issues,
        "tips": tips,
    }, ensure_ascii=False, indent=2))


def cmd_jlcut_audio(args: argparse.Namespace) -> None:
    """Create a smooth overlapping audio bridge (J-cut / L-cut style) between two tracks."""
    a = Path(args.first).resolve()
    b = Path(args.second).resolve()
    out = Path(args.out).resolve()
    if not a.is_file() or not b.is_file():
        raise FileNotFoundError("Missing input audio file(s)")
    xfade_sec = max(0.05, float(args.crossfade))
    out.parent.mkdir(parents=True, exist_ok=True)
    r = _run([
        "ffmpeg", "-y", "-i", str(a), "-i", str(b),
        "-filter_complex", f"[0:a][1:a]acrossfade=d={xfade_sec:.2f}:c1=tri:c2=tri[aout]",
        "-map", "[aout]", "-ar", "48000", "-ac", "2",
        str(out),
    ])
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-800:] + "\n")
        raise SystemExit(r.returncode)
    print(json.dumps({"ok": True, "crossfade_sec": xfade_sec, "out": str(out)}, ensure_ascii=False))


def main() -> None:
    p = argparse.ArgumentParser(description="V6.1 Enhance Toolkit for Film & Anime Recap Pipelines")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_mix = sub.add_parser("sidechain-mix", help="VO + sidechain-ducked BGM + loudnorm -16 LUFS")
    p_mix.add_argument("--vo", required=True)
    p_mix.add_argument("--bgm", required=True)
    p_mix.add_argument("--out", required=True)
    p_mix.add_argument("--bgm-vol", type=float, default=0.32)
    p_mix.add_argument("--threshold", type=float, default=0.03)
    p_mix.add_argument("--ratio", type=float, default=8.0)
    p_mix.add_argument("--attack-ms", type=int, default=40)
    p_mix.add_argument("--release-ms", type=int, default=260)
    p_mix.add_argument("--lufs", type=float, default=-16.0)
    p_mix.set_defaults(func=cmd_sidechain_mix)

    p_dem = sub.add_parser("demucs-prep", help="Extract clean dialogue vocals via Demucs (optional)")
    p_dem.add_argument("--input", required=True)
    p_dem.add_argument("--out-dir", required=True)
    p_dem.add_argument("--model", default="htdemucs")
    p_dem.set_defaults(func=cmd_demucs_prep)

    p_pac = sub.add_parser("pacing-report", help="Analyze shot rhythm, ASL, flash cuts & long holds (Rust-accelerated)")
    p_pac.add_argument("--video", required=True)
    p_pac.add_argument("--threshold", type=float, default=0.30)
    p_pac.add_argument("--no-rust", action="store_true", help="Force legacy FFmpeg scene filter")
    p_pac.set_defaults(func=cmd_pacing_report)

    p_win = sub.add_parser("score-window", help="Probe luma & saturation via FFmpeg signalstats")
    p_win.add_argument("--video", required=True)
    p_win.add_argument("--start", type=float, required=True)
    p_win.add_argument("--duration", type=float, default=4.0)
    p_win.set_defaults(func=cmd_score_window)

    p_srt = sub.add_parser("export-srt", help="Export draft SRT (<=16 chars/line) from v6_scripts.json")
    p_srt.add_argument("--scripts", required=True)
    p_srt.add_argument("--ep", type=int, required=True)
    p_srt.add_argument("--out", required=True)
    p_srt.add_argument("--chars-per-sec", type=float, default=5.1)
    p_srt.add_argument("--max-chars", type=int, default=16)
    p_srt.set_defaults(func=cmd_export_srt)

    p_lint = sub.add_parser("retention-lint", help="Lint v6_scripts.json for hook, open loops, VO ratio & pacing")
    p_lint.add_argument("--scripts", required=True)
    p_lint.add_argument("--ep", type=int, required=True)
    p_lint.add_argument("--chars-per-sec", type=float, default=5.1)
    p_lint.set_defaults(func=cmd_retention_lint)

    p_jl = sub.add_parser("jlcut-audio", help="Smooth J-cut / L-cut audio crossfade bridge between two clips")
    p_jl.add_argument("--first", required=True)
    p_jl.add_argument("--second", required=True)
    p_jl.add_argument("--out", required=True)
    p_jl.add_argument("--crossfade", type=float, default=0.45)
    p_jl.set_defaults(func=cmd_jlcut_audio)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
