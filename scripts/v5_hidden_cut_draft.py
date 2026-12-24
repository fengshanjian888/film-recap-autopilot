"""Propose a new V5 storyboard that moves confirmed VO cuts within approved shot windows."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from decimal import Decimal, ROUND_CEILING
from pathlib import Path

from v4_build import FPS, load_scenes, plan_vo_pieces, snap_window
from v4_common import load_project, load_targets, publish_title
from v5_render_receipt import media_identity
from v5_writer_patch import DECODER as PATCH_DECODER, expanded_board


MARGIN_FRAMES = 6
TIMING_TOLERANCE = 0.000001


def number(value, label: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} 需要为有效数字")
    return float(value)


def read_object(path: Path, label: str) -> dict:
    if not path.is_file():
        raise ValueError(f"缺少{label} {path}")
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"{label} 需要为 JSON 对象")
    return value


def predict_pieces(windows: list, duration: float, scenes: list, seg: int) -> list[tuple[float, int]]:
    try:
        raw = plan_vo_pieces(windows, duration, scenes)
    except (TypeError, ValueError, IndexError, KeyError) as exc:
        raise ValueError(f"seg[{seg}] 无法复算解说镜头 {exc}") from exc
    if not raw:
        raise ValueError(f"seg[{seg}] 没有可用的解说镜头")
    frames_total, frames_used = round(duration * FPS), 0
    result = []
    for index, (start, span) in enumerate(raw):
        frames = max(1, round(span * FPS) if index < len(raw) - 1 else frames_total - frames_used)
        result.append((start, frames))
        frames_used += frames
    return result


def matching_piece(alert: dict, row: dict, seg: int) -> tuple[int, float]:
    start = number(row.get("t0"), f"seg[{seg}] 输出起点")
    alert_start = number(alert.get("out_t"), f"seg[{seg}] 质检输出起点")
    alert_span = number(alert.get("dur"), f"seg[{seg}] 质检镜头时长")
    matches = []
    for index, (_, frames, _) in enumerate(row["pieces"]):
        span = frames / FPS
        if round(start, 2) == alert_start and round(span, 2) == alert_span:
            matches.append(index)
        start += span
    if len(matches) != 1:
        raise ValueError(f"seg[{seg}] 输出 {alert_start:.2f}s / {alert_span:.2f}s 无法唯一对应到渲染记录")
    confirmed = alert.get("inner")
    if not isinstance(confirmed, list) or not confirmed:
        raise ValueError(f"seg[{seg}] 质检记录缺少已确认的镜头切点")
    times = []
    for cut in confirmed:
        if not isinstance(cut, list) or len(cut) != 2:
            raise ValueError(f"seg[{seg}] 质检切点需要时间与分数")
        cut_time = number(cut[0], f"seg[{seg}] 切点时间")
        score = number(cut[1], f"seg[{seg}] 切点分数")
        if not alert_start < cut_time < alert_start + alert_span or score < 5.5:
            raise ValueError(f"seg[{seg}] 切点不在目标镜头内部，或分数低于质检阈值")
        times.append(cut_time)
    offset = Decimal(str(max(times))) - Decimal(str(alert_start))
    source_start = Decimal(str(number(row["pieces"][matches[0]][0], f"seg[{seg}] 原镜头起点")))
    safe_frame = ((source_start + offset) * FPS).to_integral_value(rounding=ROUND_CEILING) + MARGIN_FRAMES
    return matches[0], float(safe_frame / FPS)


def repair_segment(segment: dict, row: dict, requests: dict[int, float], scenes: list, seg: int) -> tuple[list, list[dict]]:
    duration = number(row.get("dur"), f"seg[{seg}] 渲染时长")
    windows = segment.get("shots")
    if not isinstance(windows, list) or not windows:
        raise ValueError(f"seg[{seg}] 缺少原分镜镜头窗口")
    for window in windows:
        if not isinstance(window, list) or len(window) != 2:
            raise ValueError(f"seg[{seg}] 原分镜镜头窗口需要起止时间")
        start, end = (number(t, f"seg[{seg}] 原分镜窗口时间") for t in window)
        if end <= start:
            raise ValueError(f"seg[{seg}] 原分镜镜头窗口结束时间需要大于开始时间")
    baseline = predict_pieces(windows, duration, scenes, seg)
    original = row.get("pieces")
    if not isinstance(original, list) or len(original) != len(baseline) or any(
        not isinstance(piece, list) or len(piece) != 3 or type(piece[1]) is not int
        or piece[1] != frames or abs(number(piece[0], f"seg[{seg}] 原镜头起点") - start) > TIMING_TOLERANCE
        for piece, (start, frames) in zip(original, baseline)
    ):
        raise ValueError(f"seg[{seg}] 现有分镜复算结果与成片镜头记录不匹配")

    revised = [window.copy() for window in windows]
    changed = {}
    for index, safe in sorted(requests.items()):
        old_start, frames = baseline[index]
        old_end = old_start + frames / FPS
        fits = [i for i, (start, end) in enumerate(windows)
                if start - TIMING_TOLERANCE <= old_start and old_end <= end + TIMING_TOLERANCE]
        if len(fits) != 1:
            raise ValueError(f"seg[{seg}] 镜头 {index} 无法唯一对应原分镜的镜头窗口（{len(fits)} 个匹配）")
        window = fits[0]
        start, end = windows[window]
        snapped, _ = snap_window(start, end, scenes)
        if abs(snapped - old_start) > TIMING_TOLERANCE or window in changed:
            raise ValueError(f"seg[{seg}] 镜头 {index} 使用了重复窗口或从窗口中部开始")
        if safe <= old_start or safe + frames / FPS > end + TIMING_TOLERANCE:
            raise ValueError(f"seg[{seg}] 镜头 {index} 窗口不足，安全起点 {safe:.3f}s 后仍需 {frames / FPS:.2f}s")
        revised[window][0] = safe
        changed[window] = {"segment": seg, "piece": index, "window": window,
                           "source_from": old_start, "source_to": safe, "frames": frames}

    candidate = predict_pieces(revised, duration, scenes, seg)
    if len(candidate) != len(baseline):
        raise ValueError(f"seg[{seg}] 调整会改变镜头数量")
    for index, ((old, frames), (new, new_frames)) in enumerate(zip(baseline, candidate)):
        if frames != new_frames:
            raise ValueError(f"seg[{seg}] 调整会改变镜头 {index} 的帧数，从 {frames} 到 {new_frames}")
        if index not in requests and abs(new - old) > TIMING_TOLERANCE:
            raise ValueError(f"seg[{seg}] 调整会移动无关镜头 {index}")
        if index in requests and abs(new - requests[index]) > TIMING_TOLERANCE:
            raise ValueError(f"seg[{seg}] 镜头 {index} 复算后无法落在预定安全起点")
    return revised, list(changed.values())


def propose(project_dir: Path, episode: int, qa_path: Path, output: Path) -> dict:
    project = load_project(project_dir)
    root = project["project_dir"]
    movie_dir = project["out_dir"]
    if output.is_symlink():
        raise FileExistsError(f"草稿路径已是符号链接 {output}")
    output = output.resolve()
    board_path = root / "v4_storyboards" / f"ep{episode:03d}.json"
    if output.suffix.lower() != ".json" or output.is_relative_to(board_path.parent.resolve()) or output.is_relative_to(movie_dir.resolve()):
        raise ValueError("输出需要是工作分镜和成片目录之外的新 JSON 草稿")
    if output.exists():
        raise FileExistsError(f"草稿已存在 {output}")

    targets = [row for row in load_targets(project) if int(row["ep"]) == episode]
    if len(targets) != 1:
        raise ValueError(f"第 {episode} 集无法唯一对应项目目标表")
    target = targets[0]
    case = int(target["case_id"])
    movie = movie_dir / f"{publish_title(project, target['title'])}.mp4"
    identity = media_identity(movie)
    if identity is None:
        raise ValueError(f"缺少可核验的当前成片 {movie}")

    board_bytes = board_path.read_bytes()
    board = json.loads(board_bytes.decode("utf-8-sig"))
    if not isinstance(board, dict) or int(board.get("episode", 0)) != episode or int(board.get("case_id", 0)) != case:
        raise ValueError("原分镜集号或原剧集号与项目目标表不符")
    segments = board.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("原分镜缺少 segments")
    manifest_path = root / "v4_work" / f"ep{episode:03d}" / "manifest.json"
    manifest_identity, qa_identity = media_identity(manifest_path), media_identity(qa_path)
    manifest = read_object(manifest_path, "渲染记录")
    qa = read_object(qa_path, "质检报告")
    if not isinstance(manifest.get("file"), str) or Path(manifest["file"]).resolve() != movie.resolve() or qa.get("file") != movie.name:
        raise ValueError("质检报告或渲染记录的成片文件与项目目标不匹配")
    if qa_path.stat().st_mtime_ns < max(movie.stat().st_mtime_ns, manifest_path.stat().st_mtime_ns):
        raise ValueError("质检报告早于当前成片或渲染记录，需要重新质检")
    if board_path.stat().st_mtime_ns > manifest_path.stat().st_mtime_ns:
        raise ValueError("原分镜晚于渲染记录，需要重新确认其对应的成片")
    if qa.get("rendered_movie_identity", identity) != identity:
        raise ValueError("质检报告绑定的成片与当前文件不匹配")
    if abs(number(qa.get("dur"), "质检时长") - number(manifest.get("duration"), "渲染时长")) > 2 / FPS:
        raise ValueError("质检时长与渲染记录不匹配")

    plans = manifest.get("plan")
    if not isinstance(plans, list) or len(plans) != len(segments) or any(
        not isinstance(row, dict) or type(row.get("i")) is not int for row in plans
    ):
        raise ValueError("渲染记录缺少完整的分镜段落映射")
    by_segment = {row["i"]: row for row in plans}
    if set(by_segment) != set(range(len(segments))):
        raise ValueError("渲染记录的段落编号不匹配")
    alerts = qa.get("hidden_cuts")
    if not isinstance(alerts, list) or not alerts:
        raise ValueError("质检报告没有可用于生成草稿的藏切记录")
    requests = {}
    for alert in alerts:
        if not isinstance(alert, dict) or type(alert.get("seg")) is not int or alert["seg"] not in by_segment:
            raise ValueError("质检报告的藏切段落编号不匹配")
        seg = alert["seg"]
        row, segment = by_segment[seg], segments[seg]
        if not isinstance(segment, dict) or row.get("kind") != "vo" or segment.get("type") != "vo":
            raise ValueError(f"seg[{seg}] 不属于可调整的解说镜头")
        pieces = row.get("pieces")
        if not isinstance(pieces, list) or not pieces or any(
            not isinstance(piece, list) or len(piece) != 3 or type(piece[1]) is not int or piece[1] <= 0
            for piece in pieces
        ):
            raise ValueError(f"seg[{seg}] 缺少可识别的渲染镜头")
        index, safe = matching_piece(alert, row, seg)
        selected = requests.setdefault(seg, {})
        if index in selected:
            raise ValueError(f"seg[{seg}] 镜头 {index} 有重复的质检记录")
        selected[index] = safe

    scenes = load_scenes(root, case)
    if not scenes:
        raise ValueError(f"缺少第 {case} 原剧集的镜头索引")
    changes, details = [], []
    for seg, selected in sorted(requests.items()):
        windows, adjusted = repair_segment(segments[seg], by_segment[seg], selected, scenes, seg)
        changes.append({"index": seg, "field": "shots", "value": windows})
        details.extend(adjusted)

    patch = {"base_sha256": hashlib.sha256(board_bytes).hexdigest(), "episode": episode, "changes": changes}
    patch_source = json.dumps(patch, ensure_ascii=False)
    draft = expanded_board(board_path, patch_source, PATCH_DECODER.decode(patch_source))
    if (media_identity(movie) != identity or media_identity(manifest_path) != manifest_identity
            or media_identity(qa_path) != qa_identity):
        raise ValueError("生成草稿期间成片、渲染记录或质检报告发生变化，需要重新确认")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as target_file:
        target_file.write(draft)
    return {"episode": episode, "case_id": case, "draft": str(output), "changed": details, "qa_required": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True)
    parser.add_argument("--ep", type=int, required=True)
    parser.add_argument("--qa-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(propose(args.project_dir, args.ep, args.qa_report, args.output), ensure_ascii=False))
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
