"""Render and verify a V5 hidden-cut repair in a new, isolated directory."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import v4_build
import v4_region_filters
from v4_batch_render import qa_check
from v4_common import load_project, load_targets, publish_title
from v5_hidden_cut_draft import propose, read_object
from v5_render_receipt import media_identity
from v5_resume import save_json


def audio_packets(movie: Path) -> dict:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "a", "-show_streams", "-show_packets",
        "-show_data_hash", "sha256", "-show_entries",
        "stream=codec_name,sample_rate,channels,time_base"
        ":packet=stream_index,data_hash,pts,dts,duration,pts_time,dts_time,duration_time,size"
        ":packet_side_data=side_data_type,skip_samples,discard_padding",
        "-of", "json", movie,
    ]
    result = json.loads(v4_build.run(command).stdout)
    streams, packets = result.get("streams"), result.get("packets")
    required = {"data_hash", "pts", "duration", "pts_time", "duration_time", "size"}
    if (not isinstance(streams, list) or len(streams) != 1 or not isinstance(packets, list) or not packets
            or any(not required <= packet.keys() for packet in packets)):
        raise ValueError(f"无法核验唯一且时间完整的音轨 {movie.name}")
    return {"stream": streams[0], "packets": packets}


def render_video(project: dict, source: Path, old_movie: Path, subtitles: Path, manifest: dict,
                 draft_result: dict, work: Path) -> Path:
    revised = {(change["segment"], change["piece"]): change for change in draft_result["changed"]}
    used, clips = set(), []
    raw_w, raw_h, width, height = v4_build.probe_video_dims(source)
    src_fps = v4_build.probe_video_fps(source)
    cleanup = v4_region_filters.filters_for_cleanup(project.get("hardsub_cleanup"), (raw_w, raw_h))
    exclusions = v4_build.load_exclusions(project, draft_result["case_id"])
    jobs = []
    for segment in manifest["plan"]:
        for index, piece in enumerate(segment["pieces"]):
            start, frames, motion = piece
            key = (segment["i"], index)
            if key in revised:
                change = revised[key]
                if segment["kind"] != "vo" or abs(start - change["source_from"]) > 0.000001 or frames != change["frames"]:
                    raise ValueError(f"原渲染记录无法核对修改映射 {key}")
                start = change["source_to"]
                piece[0] = start
                used.add(key)
            if exclusions:
                v4_build.check_piece(start, start + frames / v4_build.FPS, exclusions, segment["i"])
            clip = work / f"c{len(clips) + 1:03d}.mp4"
            recipe = v4_build.piece_recipe(source, start, frames, motion, width, height,
                                           project["crop_y_bias"], project.get("crop_edge_pct", 0), cleanup,
                                           src_fps)
            clips.append(clip)
            jobs.append([*recipe, clip])
    if used != revised.keys() or not jobs:
        raise ValueError("渲染记录未完整覆盖待修改镜头")
    with ThreadPoolExecutor(max_workers=3) as pool:
        for task in pool.map(v4_build.run, jobs):
            pass

    concat = work / "list.txt"
    concat.write_text("".join(f"file '{clip.name}'\n" for clip in clips), encoding="utf-8")
    shutil.copyfile(subtitles, work / "subs.ass")
    candidate = work / old_movie.name
    command = [
        "ffmpeg", "-filter_threads", "2", "-v", "error", "-n",
        "-f", "concat", "-safe", "0", "-i", str(concat), "-i", str(old_movie),
        "-map", "0:v:0", "-map", "1:a:0", "-vf", "ass=subs.ass",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-r", str(v4_build.FPS), "-c:a", "copy", "-movflags", "+faststart", str(candidate),
    ]
    completed = subprocess.run(command, cwd=work, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if completed.returncode:
        raise RuntimeError(f"候选成片封装失败 {completed.stderr[-1500:]}")
    return candidate


def repair(project_dir: Path, episode: int, destination: Path) -> dict:
    project = load_project(project_dir)
    root = project["project_dir"]
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"需要使用新的输出目录 {destination}")
    destination = destination.resolve()
    output_root = project["out_dir"].resolve()
    protected = [output_root, *(root / name for name in
                 ("v4_storyboards", "v4_work", "v4_reports", "_tv_cache", "source_exclusions"))]
    if any(destination.is_relative_to(path.resolve()) for path in protected):
        raise ValueError("输出目录需要位于在用分镜、片源、成片和工作目录之外")
    if not destination.parent.is_dir():
        raise ValueError(f"输出目录的父目录不存在 {destination.parent}")
    targets = [row for row in load_targets(project) if int(row["ep"]) == episode]
    if len(targets) != 1:
        raise ValueError(f"项目目标表无法唯一匹配第 {episode} 集")
    target = targets[0]
    case = int(target["case_id"])
    work = root / "v4_work" / f"ep{episode:03d}"
    board = root / "v4_storyboards" / f"ep{episode:03d}.json"
    source = root / "_tv_cache" / f"tv{case:02d}.mp4"
    subtitles = work / "subs.ass"
    manifest_path = work / "manifest.json"
    old_movie = output_root / f"{publish_title(project, target['title'])}.mp4"
    inputs = [board, source, subtitles, manifest_path, old_movie, root / "project_config.json"]
    original_identity = {path: media_identity(path) for path in inputs}
    for path, identity in original_identity.items():
        if identity is None:
            raise ValueError(f"缺少可核验的原始输入 {path}")
    exclusions = root / "source_exclusions" / f"tv{case:02d}.json"
    original_identity[exclusions] = media_identity(exclusions)
    if subtitles.stat().st_mtime_ns > manifest_path.stat().st_mtime_ns:
        raise ValueError("旧字幕晚于对应渲染记录，需要先确认其版本")
    manifest = read_object(manifest_path, "渲染记录")
    if not isinstance(manifest.get("file"), str) or Path(manifest["file"]).resolve() != old_movie.resolve():
        raise ValueError("渲染记录与当前原成片不匹配")

    destination.mkdir()
    baseline_dir = destination / "original_qa"
    baseline_dir.mkdir()
    baseline = qa_check(old_movie, baseline_dir, manifest)
    repair_info = propose(root, episode, baseline_dir / "qa.json", destination / "draft" / board.name)
    original_audio = audio_packets(old_movie)
    frames = baseline.get("frame_timing", {}).get("frames")
    planned_frames = sum(piece[1] for segment in manifest["plan"] for piece in segment["pieces"])
    if type(frames) is not int or frames <= 1 or frames != planned_frames:
        raise ValueError(f"原成片帧数与渲染镜头帧数不匹配 {frames} / {planned_frames}")

    for field in ("render_receipt", "cut_cache"):
        manifest.pop(field, None)
    candidate_qa_dir = destination / "repaired_qa"
    candidate_qa_dir.mkdir()
    final = destination / old_movie.name
    with TemporaryDirectory(prefix=".frames_", dir=destination) as stage:
        candidate = render_video(project, source, old_movie, subtitles, manifest, repair_info, Path(stage))
        repaired = qa_check(candidate, candidate_qa_dir, manifest)
        if repaired.get("pass") is not True or repaired.get("hidden_cuts") != []:
            raise ValueError(f"候选未满足完整质检及藏切清零要求，请查看 {candidate_qa_dir / 'qa.json'}")
        if repaired.get("frame_timing", {}).get("frames") != frames:
            raise ValueError(f"候选与原成片帧数不同，请查看 {candidate_qa_dir / 'qa.json'}")
        if audio_packets(candidate) != original_audio:
            raise ValueError("原成片与候选的音频包哈希、时间戳、时长或音轨配置不一致")
        if any(media_identity(path) != identity for path, identity in original_identity.items()):
            raise ValueError("生成候选期间原始输入发生变化")
        if final.exists() or final.is_symlink():
            raise FileExistsError(f"候选成片目标已存在 {final}")
        candidate.rename(final)

    manifest["file"] = str(final)
    save_json(destination / "manifest.json", manifest)
    packet_hash = hashlib.sha256(json.dumps(original_audio, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    result = {
        "episode": episode, "case_id": case, "file": str(final), "draft": repair_info["draft"],
        "hidden_cuts_before": len(baseline["hidden_cuts"]), "hidden_cuts_after": 0,
        "frames": frames, "audio_packet_count": len(original_audio["packets"]), "audio_packet_timing_sha256": packet_hash,
        "audio_unchanged": True, "qa_verified": True,
    }
    save_json(destination / "repair_proof.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--ep", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(repair(args.project_dir, args.ep, args.output_dir), ensure_ascii=False))
    except (OSError, ValueError, RuntimeError, TypeError, KeyError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
