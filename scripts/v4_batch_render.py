"""通用 V4 批量渲染 + 硬指标质检 + 中间件清理调度器。

用法：
  python v4_batch_render.py --project-dir <PROJ> --wave 1 --skip-existing
  python v4_batch_render.py --project-dir <PROJ> --eps 1 2 3
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_build  # noqa: E402
import v4_common  # noqa: E402
from v5_media_review import frame_timing
from v5_render_receipt import digest_file, input_context, media_identity, verify_manifest


def run_cmd(cmd: list[str], timeout: float = 300.0) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"cmd timed out after {timeout}s: {' '.join(map(str, cmd))[:300]}") from exc


def qa_check(mp4: Path, work_dir: Path, manifest: dict) -> dict:
    pr = json.loads(
        run_cmd(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height,r_frame_rate",
                 "-of", "json", str(mp4)]).stdout
    )
    dur = float(pr["format"]["duration"])
    audio_check = run_cmd(["ffmpeg", "-hide_banner", "-nostats", "-xerror", "-i", str(mp4),
                           "-vn", "-af", "silencedetect=n=-45dB:d=0.8,ebur128=peak=true", "-f", "null", "-"])
    if audio_check.returncode:
        raise RuntimeError(f"音频无法完整解码 {mp4.name}: {audio_check.stderr[-400:]}")
    ln = audio_check.stderr
    lufs = float(re.findall(r"I:\s*(-?[\d.]+) LUFS", ln)[-1])
    tp = float(re.findall(r"Peak:\s*(-?[\d.]+) dBFS", ln)[-1])
    lra = float(re.findall(r"LRA:\s*([\d.]+) LU", ln)[-1])
    sil = re.findall(r"silence_start: ([\d.]+)", ln)

    sheet = work_dir / "qa_sheet.jpg"
    hook_strip = work_dir / "hook_strip.jpg"
    video_filters = (
        "[0:v]split=3[metrics_in][sheet_in][hook_in];"
        "[metrics_in]blackdetect=d=0.3:pix_th=0.10,freezedetect=n=-60dB:d=1.2,scale=320:-2,scdet=threshold=3[metrics];"
        f"[sheet_in]fps=16/{dur:.2f},scale=420:-2,tile=4x4[sheet];"
        "[hook_in]fps=6/9.6,scale=320:-2,tile=6x1[hook]"
    )
    video_check = run_cmd(["ffmpeg", "-hide_banner", "-nostats", "-xerror", "-y", "-i", str(mp4),
                           "-filter_complex", video_filters,
                           "-map", "[metrics]", "-an", "-f", "null", "-",
                           "-map", "[sheet]", "-frames:v", "1", str(sheet),
                           "-map", "[hook]", "-t", "10", "-frames:v", "1", str(hook_strip)])
    if video_check.returncode:
        raise RuntimeError(f"画面无法完整解码 {mp4.name}: {video_check.stderr[-400:]}")
    bl = video_check.stderr
    blacks = re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", bl)
    freezes = re.findall(r"freeze_start: ([\d.]+)", bl)

    cuts = [(float(t), float(s)) for s, t in re.findall(r"lavfi\.scd\.score:\s*([\d.]+),\s*lavfi\.scd\.time:\s*([\d.]+)", bl)]
    hidden_cuts = []
    for p in manifest["plan"]:
        if p["kind"] != "vo":
            continue
        t = p["t0"]
        for pc in p["pieces"]:
            d = pc[1] / 25.0
            inner = [(round(c, 2), round(s, 1)) for c, s in cuts if t + 0.18 < c < t + d - 0.18 and s >= 5.5]
            if inner:
                hidden_cuts.append({"seg": p["i"], "out_t": round(t, 2), "dur": round(d, 2), "inner": inner})
            t += d

    timing = frame_timing(mp4, 25)
    smooth = timing["frames"] > 1 and not (timing["missing_timestamps"] or timing["gaps"] or timing["duplicates"])
    passed = (-17.2 <= lufs <= -14.8) and (tp <= -1.0) and (not blacks) and (not sil) and (not freezes) and (dur >= 75.0) and smooth
    res = {
        "file": mp4.name, "dur": round(dur, 2), "LUFS": lufs, "TP": tp, "LRA": lra,
        "black": blacks, "freezes_gt12": freezes, "silences_gt08": sil, "hidden_cuts": hidden_cuts, "frame_timing": timing,
        "avg_shot": manifest["avg_shot"], "vo_share": manifest["vo_share"],
        "orig_share": manifest["orig_share"], "hook_strip": str(hook_strip), "pass": passed,
    }
    (work_dir / "qa.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def cleanup_heavy(work_dir: Path) -> None:
    for pat in ("c*.mp4", "vo_*.wav", "orig_*.wav"):
        for p in work_dir.glob(pat):
            p.unlink(missing_ok=True)
    for name in ("mix_raw.wav", "mix_norm.wav"):
        (work_dir / name).unlink(missing_ok=True)


def limit_peaks(mp4: Path, work_dir: Path) -> bool:
    from v5_resume import save_json

    manifest = json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))
    with TemporaryDirectory(prefix=".peak_repair_", dir=mp4.parent) as temporary:
        folder = Path(temporary)
        staged = folder / mp4.name
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(mp4), "-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy",
             "-af", "alimiter=limit=0.78:attack=3:release=50:level=false:latency=1",
             "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(staged)],
            check=True,
            timeout=300,
        )
        qa = qa_check(staged, folder, manifest)
        if not qa["pass"]:
            print(f"[PEAK] 复检未通过 {mp4.name} | LUFS={qa['LUFS']} TP={qa['TP']}", flush=True)
            return False
        staged.replace(mp4)
        qa["hook_strip"] = str(work_dir / "hook_strip.jpg")
        save_json(work_dir / "qa.json", qa)
    print(f"[PEAK] PASS {mp4.name} | LUFS={qa['LUFS']} TP={qa['TP']}", flush=True)
    return True


def pending_qa(project: dict, board: Path, case: int, movie: Path, work: Path) -> tuple[dict, list[int]] | None:
    from v5_resume import read_json

    identity = media_identity(movie)
    if identity is None or movie.is_symlink():
        return None
    root = project["project_dir"]
    source = root / "_tv_cache" / f"tv{case:02d}.mp4"
    exclusions = root / "source_exclusions" / f"tv{case:02d}.json"
    try:
        movie_time = movie.stat().st_mtime_ns
        if board.stat().st_mtime_ns > movie_time or (exclusions.is_file() and exclusions.stat().st_mtime_ns > movie_time):
            return None
        qa_path = work / "qa.json"
        qa = read_json(qa_path)
        if (isinstance(qa, dict) and qa.get("file") == movie.name and type(qa.get("pass")) is bool
                and qa.get("rendered_movie_identity", identity) == identity and qa_path.stat().st_mtime_ns >= movie_time):
            return None
        manifest = read_json(work / "manifest.json")
        context = input_context(project, board, case, v4_build.cut_inputs(source))
        receipt = verify_manifest(manifest, movie, context, work)
        if receipt and digest_file(movie) == receipt.get("movie_sha256") and media_identity(movie) == identity:
            return manifest, identity
    except (OSError, ValueError, TypeError):
        return None
    return None


def resume_qa_check(project: dict, board: Path, case: int, movie: Path, work: Path,
                    manifest: dict, identity: list[int]) -> dict:
    from v5_resume import save_json

    with TemporaryDirectory(prefix=".qa_resume_", dir=work) as folder:
        staged = Path(folder)
        qa = qa_check(movie, staged, manifest)
        source = project["project_dir"] / "_tv_cache" / f"tv{case:02d}.mp4"
        context = input_context(project, board, case, v4_build.cut_inputs(source))
        if media_identity(movie) != identity or not verify_manifest(manifest, movie, context, work):
            raise RuntimeError(f"续跑质检期间成片或渲染输入发生变化 {movie.name}")
        for name in ("qa_sheet.jpg", "hook_strip.jpg"):
            if (staged / name).is_file():
                (staged / name).replace(work / name)
        qa["hook_strip"] = str(work / "hook_strip.jpg")
        qa["rendered_movie_identity"] = identity
        save_json(work / "qa.json", qa)
    return qa


def main() -> None:
    from v5_resume import project_lock

    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", required=True)
    ap.add_argument("--wave", type=int)
    ap.add_argument("--eps", nargs="*", type=int, default=[])
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--keep-temp", action="store_true")
    ap.add_argument("--resume-qa", action="store_true", help="Resume missing QA for a verified completed native V5 render")
    ap.add_argument("--repair-peaks", action="store_true", help="Copy the video stream and repair true peaks, then recheck")
    ap.add_argument("--ep-timeout", type=int, default=int(os.environ.get("RECAP_EP_TIMEOUT", "600")),
                    help="Hard per-episode watchdog timeout in seconds (0 disables)")
    args = ap.parse_args()

    proj = v4_common.load_project(args.project_dir)
    pdir = proj["project_dir"]
    sb_dir = pdir / "v4_storyboards"
    reports_dir = pdir / "v4_reports"
    reports_dir.mkdir(exist_ok=True)

    targets = v4_common.load_targets(proj)
    target_by_ep = {int(x["ep"]): x for x in targets}

    if args.eps:
        eps = sorted(args.eps)
        tag = f"eps_{eps[0]}_{eps[-1]}"
    elif args.wave:
        c0, c1 = v4_common.wave_case_range(proj, args.wave)
        eps = sorted(int(x["ep"]) for x in targets if c0 <= int(x["case_id"]) <= c1)
        tag = f"wave{args.wave}"
    else:
        ap.error("Specify --wave or --eps")

    report_path = reports_dir / f"{tag}_qa.json"
    done_by_ep = {}
    if report_path.is_file():
        try:
            done_by_ep = {r["ep"]: r for r in json.loads(report_path.read_text(encoding="utf-8")).get("items", [])}
        except Exception:
            done_by_ep = {}

    t_start = time.time()
    ok_cnt = fail_cnt = 0
    cached_tts_only = False
    for idx, ep in enumerate(eps, 1):
        sb_path = sb_dir / f"ep{ep:03d}.json"
        if not sb_path.is_file():
            print(f"[{idx}/{len(eps)}] EP{ep:03d} SKIP (storyboard missing)", flush=True)
            continue
        info = target_by_ep[ep]
        out_mp4 = proj["out_dir"] / f"{v4_common.publish_title(proj, info['title'])}.mp4"
        work_dir = pdir / "v4_work" / f"ep{ep:03d}"
        if args.repair_peaks:
            try:
                with project_lock(reports_dir, f"ep{ep:03d}"):
                    repaired = limit_peaks(out_mp4, work_dir)
                if repaired:
                    ok_cnt += 1
                else:
                    fail_cnt += 1
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
                fail_cnt += 1
                print(f"[PEAK] EP{ep:03d} 限幅失败：{exc}", flush=True)
            continue
        if args.skip_existing and out_mp4.is_file() and (work_dir / "qa.json").is_file():
            old_qa = json.loads((work_dir / "qa.json").read_text(encoding="utf-8"))
            if old_qa.get("pass"):
                print(f"[{idx}/{len(eps)}] EP{ep:03d} ALREADY PASSED ({old_qa['dur']}s, {old_qa['LUFS']} LUFS)", flush=True)
                ok_cnt += 1
                continue

        t0 = time.perf_counter()
        ep_watchdog: threading.Timer | None = None
        if args.ep_timeout and args.ep_timeout > 0:
            def _on_ep_timeout(ep_num: int = ep, started: float = t0, limit: int = args.ep_timeout) -> None:
                elapsed = round(time.perf_counter() - started, 1)
                msg = f"Watchdog timeout: EP{ep_num:03d} stalled > {limit}s ({elapsed}s)"
                print(f"\n[WATCHDOG] {msg} — flushing report and exiting with code 124", flush=True)
                done_by_ep[ep_num] = {"ep": ep_num, "pass": False, "error": msg, "elapsed_s": elapsed}
                try:
                    report_path.write_text(
                        json.dumps({
                            "tag": tag, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "ok": ok_cnt, "fail": fail_cnt + 1, "watchdog_ep": ep_num,
                            "items": [done_by_ep[k] for k in sorted(done_by_ep)],
                        }, ensure_ascii=False, indent=1),
                        encoding="utf-8",
                    )
                except OSError:
                    pass
                os._exit(124)

            ep_watchdog = threading.Timer(float(args.ep_timeout), _on_ep_timeout)
            ep_watchdog.daemon = True
            ep_watchdog.start()
        try:
            with project_lock(reports_dir, f"ep{ep:03d}"):
                pending = None
                if args.resume_qa:
                    case = int(info["case_id"])
                    pending = pending_qa(proj, sb_path, case, out_mp4, work_dir)
                if pending is not None:
                    man, identity = pending
                    print(f"\n[{idx}/{len(eps)}] [QA RESUME] EP{ep:03d} ({info['title']})", flush=True)
                    render_completed = t0
                    qa = resume_qa_check(proj, sb_path, case, out_mp4, work_dir, man, identity)
                else:
                    print(f"\n[{idx}/{len(eps)}] Building EP{ep:03d} ({info['title']})...", flush=True)
                    man = v4_build.build(proj, sb_path, cached_tts_only=cached_tts_only)
                    render_completed = time.perf_counter()
                    qa = qa_check(Path(man["file"]), work_dir, man)
                qa_completed = time.perf_counter()
                qa["ep"] = ep
                qa["render_s"] = round(render_completed - t0, 1)
                qa["qa_s"] = round(qa_completed - render_completed, 1)
                qa["elapsed_s"] = round(qa_completed - t0, 1)
                done_by_ep[ep] = qa
                if qa["pass"]:
                    ok_cnt += 1
                    if not args.keep_temp:
                        cleanup_heavy(work_dir)
                else:
                    fail_cnt += 1
            print(
                f"  -> {'PASS' if qa['pass'] else 'FAIL'} | {qa['dur']}s | LUFS={qa['LUFS']} TP={qa['TP']} "
                f"black={len(qa['black'])} sil={len(qa['silences_gt08'])} hcuts={len(qa['hidden_cuts'])} | {qa['elapsed_s']}s",
                flush=True,
            )
        except Exception as e:  # noqa: BLE001
            fail_cnt += 1
            if isinstance(e, v4_build.FishTtsUnavailable) and not cached_tts_only:
                cached_tts_only = True
                print("[TTS] 已用完配音服务重试，本批继续处理已有完整配音缓存的集数", flush=True)
            print(f"  -> ERROR EP{ep:03d}: {e}", flush=True)
            done_by_ep[ep] = {"ep": ep, "pass": False, "error": str(e),
                              "elapsed_s": round(time.perf_counter() - t0, 1)}
            if isinstance(e, v4_build.FishTtsFatal):
                report_path.write_text(json.dumps({"tag": tag, "items": list(done_by_ep.values())}, ensure_ascii=False, indent=1), encoding="utf-8")
                sys.exit(2)
        finally:
            if ep_watchdog is not None:
                ep_watchdog.cancel()

        report_path.write_text(
            json.dumps({
                "tag": tag, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "ok": ok_cnt, "fail": fail_cnt,
                "items": [done_by_ep[k] for k in sorted(done_by_ep)],
            }, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )

    print(f"\n=== BATCH {tag} DONE in {(time.time()-t_start)/60:.1f} min | PASS={ok_cnt} FAIL={fail_cnt} ===", flush=True)
    if args.repair_peaks and fail_cnt:
        sys.exit(1)
    if cached_tts_only:
        sys.exit(v4_build.FISH_OUTAGE_EXIT)


if __name__ == "__main__":
    main()
