"""Check archived V5 videos against their manifests without changing production QA."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from v4_batch_render import qa_check
from v4_build import FPS
from v4_common import load_project, load_targets, publish_title
from v5_render_receipt import media_identity
from v5_resume import save_json


def valid_seconds(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def check_manifest(manifest: dict, movie: Path) -> tuple[int, float]:
    declared = manifest.get("file")
    if (not isinstance(declared, str) or Path(declared).name != movie.name
            or Path(declared).resolve() != movie.resolve()):
        raise ValueError("渲染清单中的成片文件与目标标题或路径不匹配")
    plan = manifest.get("plan")
    duration = manifest.get("duration")
    if not isinstance(plan, list) or not plan or not valid_seconds(duration):
        raise ValueError("渲染清单缺少镜头计划或有效时长")
    frames, segments = 0, set()
    for segment in plan:
        if (not isinstance(segment, dict) or type(segment.get("i")) is not int
                or segment["i"] in segments or segment.get("kind") not in ("vo", "orig")):
            raise ValueError("渲染清单段落编号重复或类型无效")
        segments.add(segment["i"])
        pieces = segment.get("pieces")
        if not isinstance(pieces, list) or not pieces or any(
            not isinstance(piece, list) or len(piece) != 3 or type(piece[1]) is not int or piece[1] < 1
            for piece in pieces
        ):
            raise ValueError(f"渲染清单 seg[{segment['i']}] 缺少可核对的镜头帧数")
        frames += sum(piece[1] for piece in pieces)
    if abs(frames / FPS - duration) > 0.01:
        raise ValueError(f"渲染清单帧数和时长不匹配（{frames} 帧 / {duration} 秒）")
    return frames, float(duration)


def inspect_episode(project: dict, target: dict, destination: Path, shared_inputs: dict) -> dict:
    ep = int(target["ep"])
    root = project["project_dir"]
    name = f"ep{ep:03d}"
    manifest_path = root / "v4_work" / name / "manifest.json"
    movie = project["out_dir"] / f"{publish_title(project, target['title'])}.mp4"
    row = {
        "episode": ep, "case_id": int(target["case_id"]), "file": movie.name,
        "status": "missing", "seconds": None, "pass": None,
        "hidden_cut_count": None, "hidden_cuts": None, "report": None,
    }
    identities = {movie: media_identity(movie), manifest_path: media_identity(manifest_path)}
    if not all(identities.values()):
        row["missing_inputs"] = [str(path) for path, identity in identities.items() if identity is None]
        row["reason"] = "缺少现存成片或对应的有效渲染清单"
        return row

    try:
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw.decode("utf-8-sig"))
        if not isinstance(manifest, dict):
            raise ValueError("渲染清单需要为 JSON 对象")
        expected_frames, expected_seconds = check_manifest(manifest, movie)
    except (OSError, ValueError, TypeError) as exc:
        return {**row, "status": "manifest_mismatch", "reason": str(exc)}

    inputs = {**shared_inputs, **identities}
    evidence = {
        "movie": str(movie), "movie_identity": identities[movie],
        "manifest": str(manifest_path), "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "manifest_identity": identities[manifest_path],
    }
    if any(media_identity(path) != identity for path, identity in inputs.items()):
        return {**row, "status": "changed_inputs", "reason": "扫描前成片或项目输入发生变化", "inputs": evidence}

    directory = destination / name
    try:
        directory.mkdir()
        qa = qa_check(movie, directory, manifest)
        actual_frames = qa["frame_timing"]["frames"]
        actual_seconds = qa["dur"]
        hidden = qa["hidden_cuts"]
        if not isinstance(hidden, list) or type(qa["pass"]) is not bool or qa.get("file") != movie.name:
            raise ValueError("质检返回记录缺少可核对的结论或成片文件名")
        row.update(qa_pass=qa["pass"], hidden_cut_count=len(hidden), hidden_cuts=hidden,
                   report=f"{name}/qa.json", inputs=evidence,
                   frames=actual_frames, seconds=actual_seconds if valid_seconds(actual_seconds) else None)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, IndexError, subprocess.CalledProcessError) as exc:
        return {**row, "status": "check_error", "reason": str(exc), "inputs": evidence}

    if any(media_identity(path) != identity for path, identity in inputs.items()):
        return {**row, "status": "changed_inputs", "reason": "扫描期间成片或项目输入发生变化"}
    if (type(actual_frames) is not int or actual_frames != expected_frames or not valid_seconds(actual_seconds)
            or abs(actual_seconds - expected_seconds) > 2 / FPS):
        return {**row, "status": "media_mismatch", "reason":
                f"实际 {actual_frames} 帧 / {actual_seconds} 秒，清单 {expected_frames} 帧 / {expected_seconds} 秒"}
    return {**row, "status": "passed" if qa["pass"] else "qa_failed", "pass": qa["pass"],
            **({} if qa["pass"] else {"reason": "未通过 V5 完整质检，详见逐集报告"})}


def selected_rows(targets: list[dict], bounds: list[int] | None, episodes: list[int] | None) -> tuple[list[dict], list[dict]]:
    indexed = {int(target["ep"]): target for target in targets}
    if not indexed or len(indexed) != len(targets) or min(indexed) < 1:
        raise ValueError("项目目标表需要包含不重复的正整数集号")
    if episodes is not None:
        if not episodes or min(episodes) < 1 or len(set(episodes)) != len(episodes):
            raise ValueError("--eps 需要为不重复的正整数集号")
        return ([indexed[ep] for ep in sorted(episodes) if ep in indexed],
                [{"episode": ep, "status": "not_in_targets", "reason": "项目目标表没有此集"}
                 for ep in sorted(episodes) if ep not in indexed])

    start, end = bounds
    if start < 1 or end < start:
        raise ValueError("--range 需要为正整数且按起止顺序填写")
    selected, missing, cursor = [], [], start
    for ep in sorted(indexed):
        if not start <= ep <= end:
            continue
        if cursor < ep:
            missing.append({"range": [cursor, ep - 1], "status": "not_in_targets", "reason": "项目目标表没有这些集"})
        selected.append(indexed[ep])
        cursor = ep + 1
    if cursor <= end:
        missing.append({"range": [cursor, end], "status": "not_in_targets", "reason": "项目目标表没有这些集"})
    return selected, missing


def archive_qa(project_dir: Path, bounds: list[int] | None, episodes: list[int] | None, output: Path,
               workers: int) -> dict:
    config = project_dir.resolve() / "project_config.json"
    config_identity = media_identity(config)
    project = load_project(project_dir)
    targets_path = project["targets_file"]
    shared = {config: config_identity, targets_path: media_identity(targets_path)}
    selected, missing = selected_rows(load_targets(project), bounds, episodes)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"需要使用新输出目录 {output}")
    output = output.resolve()
    protected = [project["out_dir"], *(project["project_dir"] / name for name in
                 ("v4_work", "v4_storyboards", "v4_reports", "_tv_cache", "source_exclusions"))]
    if any(output.is_relative_to(path.resolve()) for path in protected):
        raise ValueError("质检输出目录需要位于在用工作、成片和片源目录之外")
    output.mkdir()

    def inspect(target):
        try:
            return inspect_episode(project, target, output, shared)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return {"episode": int(target["ep"]), "status": "check_error", "reason": str(exc)}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        checked = list(pool.map(inspect, selected))
    rows = sorted([*checked, *missing], key=lambda row: row.get("episode", row.get("range", [0])[0]))
    counts = {}
    for row in rows:
        count = row["range"][1] - row["range"][0] + 1 if "range" in row else 1
        counts[row["status"]] = counts.get(row["status"], 0) + count
    hidden = [row["episode"] for row in checked if row.get("hidden_cut_count") and row.get("pass") is not None]
    result = {
        "status": "complete" if all(row["status"] == "passed" for row in rows) else "has_issues",
        "series": project["album"],
        "range": bounds,
        "episodes_requested": sorted(episodes) if episodes is not None else None,
        "counts": counts,
        "episodes_with_hidden_cuts": hidden,
        "episodes": rows,
    }
    save_json(output / "archive_qa.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--range", nargs=2, type=int, metavar=("START", "END"))
    selection.add_argument("--eps", nargs="+", type=int)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    try:
        result = archive_qa(args.project_dir, args.range, args.eps, args.output_dir, args.workers)
        print(json.dumps({"status": result["status"], "counts": result["counts"],
                          "episodes_with_hidden_cuts": result["episodes_with_hidden_cuts"],
                          "report": str(args.output_dir.resolve() / "archive_qa.json")}, ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"{exc}\n")
    sys.exit(0 if result["status"] == "complete" else 1)


if __name__ == "__main__":
    main()
