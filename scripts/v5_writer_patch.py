"""Prepare and expand small editorial patches against an existing V5 storyboard."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from codecs import BOM_UTF8
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory


EDITABLE = {"vo": ("text", "shots"), "orig": ("subs",)}
WHITESPACE = re.compile(r"[ \t\r\n]*")
STRING_OR_WHITESPACE = re.compile(r'"(?:[^"\\]|\\.)*"|[ \t\r\n]+')


def unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"JSON 字段重复 {name}")
        result[name] = value
    return result


def invalid_constant(name: str):
    raise ValueError(f"JSON 数字无效 {name}")


DECODER = json.JSONDecoder(object_pairs_hook=unique_object, parse_float=Decimal, parse_constant=invalid_constant)


def read_object(path: Path) -> tuple[bytes, str, dict]:
    raw = path.read_bytes()
    source = raw.decode("utf-8-sig")
    parsed = DECODER.decode(source)
    if not isinstance(parsed, dict):
        raise ValueError(f"需要 JSON 对象 {path.name}")
    return raw, source, parsed


def members(source: str, start: int) -> dict[str | int, tuple[int, int]]:
    """Locate direct value spans in a container after the JSON has been validated."""
    is_object = source[start] == "{"
    close = "}" if is_object else "]"
    position = WHITESPACE.match(source, start + 1).end()
    spans = {}
    while source[position] != close:
        if is_object:
            key, position = DECODER.raw_decode(source, position)
            colon = WHITESPACE.match(source, position).end()
            position = WHITESPACE.match(source, colon + 1).end()
        else:
            key = len(spans)
        _, end = DECODER.raw_decode(source, position)
        spans[key] = position, end
        position = WHITESPACE.match(source, end).end()
        if source[position] == ",":
            position = WHITESPACE.match(source, position + 1).end()
    return spans


def read_board(path: Path) -> tuple[bytes, str, int, list]:
    raw, source, board = read_object(path)
    episode = board.get("episode")
    if isinstance(episode, str) and re.fullmatch(r"[0-9]+", episode):
        episode = int(episode)
    if type(episode) is not int or episode < 1:
        raise ValueError("原分镜 episode 需要为正整数")
    segments = board.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("原分镜 segments 需要为非空数组")
    return raw, source, episode, segments


def editable_fields(segments: list, index: int) -> tuple[str, ...]:
    if type(index) is not int or not 0 <= index < len(segments):
        raise ValueError(f"段落索引无效 {index!r}")
    segment = segments[index]
    if not isinstance(segment, dict):
        raise ValueError(f"第 {index} 段需要为分镜对象")
    kind = segment.get("type")
    if not isinstance(kind, str) or kind not in EDITABLE:
        raise ValueError(f"第 {index} 段需要为 vo 或 orig 类型")
    return tuple(field for field in EDITABLE[kind] if field in segment)


def array_spans(source: str, field: str) -> dict:
    start = WHITESPACE.match(source, 0).end()
    return members(source, members(source, start)[field][0])


def prepare(board_path: Path, indexes: list[int]) -> str:
    raw, source, episode, segments = read_board(board_path)
    if not indexes or len(set(indexes)) != len(indexes):
        raise ValueError("请选择至少一个不重复的段落索引")
    segment_spans = array_spans(source, "segments")
    selected = []
    for index in indexes:
        fields = editable_fields(segments, index)
        if not fields:
            raise ValueError(f"第 {index} 段没有可替换的现有字段")
        values = members(source, segment_spans[index][0])
        snippets = []
        for field in fields:
            start, end = values[field]
            compact = STRING_OR_WHITESPACE.sub(lambda m: m[0] if m[0].startswith('"') else "", source[start:end])
            snippets.append(f'"{field}":{compact}')
        selected.append(f'{{"index":{index},"type":"{segments[index]["type"]}","fields":{{{",".join(snippets)}}}}}')
    return f'{{"base_sha256":"{hashlib.sha256(raw).hexdigest()}","episode":{episode},"segments":[{",".join(selected)}]}}'


def is_number(value) -> bool:
    return type(value) is int or (isinstance(value, Decimal) and value.is_finite())


def validate_value(field: str, value) -> None:
    if field == "text":
        if not isinstance(value, str):
            raise ValueError("text 需要为字符串")
        return
    width = 2 if field == "shots" else 3
    if not isinstance(value, list) or any(
        not isinstance(row, list) or len(row) != width or not all(is_number(n) for n in row[:2])
        or (field == "subs" and not isinstance(row[2], str))
        for row in value
    ):
        shape = "[开始秒,结束秒]" if field == "shots" else "[开始秒,结束秒,字幕]"
        raise ValueError(f"{field} 需要为 {shape} 的数组")


def expanded_board(board_path: Path, patch_source: str, patch: dict) -> bytes:
    raw, source, episode, segments = read_board(board_path)
    if set(patch) != {"base_sha256", "episode", "changes"}:
        raise ValueError("补丁应包含 base_sha256、episode 和 changes")
    if patch["base_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("补丁与当前原分镜的 SHA-256 不一致")
    if type(patch["episode"]) is not int or patch["episode"] != episode:
        raise ValueError("补丁集号与当前原分镜不一致")
    changes = patch["changes"]
    if not isinstance(changes, list) or not changes:
        raise ValueError("changes 需要为非空数组")
    segment_spans = array_spans(source, "segments")
    patch_spans = array_spans(patch_source, "changes")
    replacements = {}
    for ordinal, change in enumerate(changes):
        if not isinstance(change, dict) or set(change) != {"index", "field", "value"}:
            raise ValueError("每条补丁应包含 index、field 和 value")
        index, field = change["index"], change["field"]
        if not isinstance(field, str) or field not in editable_fields(segments, index):
            raise ValueError(f"第 {index} 段的目标字段不允许替换")
        start, end = members(source, segment_spans[index][0])[field]
        if (start, end) in replacements:
            raise ValueError(f"重复修改第 {index} 段的 {field} 字段")
        validate_value(field, change["value"])
        left, right = members(patch_source, patch_spans[ordinal][0])["value"]
        replacements[start, end] = patch_source[left:right]

    # Splice validated JSON values only. All unrelated bytes, including numeric precision, remain exact.
    for (start, end), replacement in sorted(replacements.items(), reverse=True):
        source = source[:start] + replacement + source[end:]
    return (BOM_UTF8 if raw.startswith(BOM_UTF8) else b"") + source.encode("utf-8")


def expand(board_path: Path, patch_path: Path, output: Path) -> None:
    _, patch_source, patch = read_object(patch_path)
    expanded = expanded_board(board_path, patch_source, patch)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as target:
        target.write(expanded)


def expand_batch(project_dir: Path, patches_path: Path, output_dir: Path) -> None:
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(f"输出需要为新目录 {output_dir}")
    source = patches_path.read_bytes().decode("utf-8-sig")
    patches = DECODER.decode(source)
    if not isinstance(patches, list) or not patches:
        raise ValueError("批量补丁需要为非空 JSON 数组")
    spans = members(source, WHITESPACE.match(source, 0).end())
    expanded, digests = {}, set()
    for index, patch in enumerate(patches):
        if not isinstance(patch, dict):
            raise ValueError(f"第 {index + 1} 条补丁需要为 JSON 对象")
        episode, digest = patch.get("episode"), patch.get("base_sha256")
        if type(episode) is not int or episode < 1:
            raise ValueError(f"第 {index + 1} 条补丁需要有效集号")
        name = f"ep{episode:03d}.json"
        if name in expanded:
            raise ValueError(f"批量补丁集号重复 {episode}")
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"第 {episode} 集需要有效原稿 SHA-256")
        if digest in digests:
            raise ValueError(f"批量补丁的原稿 SHA-256 重复，第 {episode} 集")
        start, end = spans[index]
        try:
            expanded[name] = expanded_board(project_dir / "v4_storyboards" / name, source[start:end], patch)
        except ValueError as exc:
            raise ValueError(f"{name}，{exc}") from exc
        digests.add(digest)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".v5_patch_", dir=output_dir.parent) as temporary:
        staged = Path(temporary) / "expanded"
        staged.mkdir()
        for name, content in expanded.items():
            (staged / name).write_bytes(content)
        if output_dir.exists() or output_dir.is_symlink():
            raise FileExistsError(f"输出需要为新目录 {output_dir}")
        staged.rename(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--board", type=Path, required=True)
    prep.add_argument("--segments", type=int, nargs="+", required=True)
    apply = commands.add_parser("expand")
    apply.add_argument("--board", type=Path, required=True)
    apply.add_argument("--patch", type=Path, required=True)
    apply.add_argument("--output", type=Path, required=True, help="Write a new full storyboard for ordinary validation")
    batch = commands.add_parser("expand-batch")
    batch.add_argument("--project-dir", type=Path, required=True)
    batch.add_argument("--patches", type=Path, required=True, help="JSON array of single-episode patches")
    batch.add_argument("--output-dir", type=Path, required=True, help="Write the batch to a new directory for ordinary validation")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            print(prepare(args.board, args.segments))
        elif args.command == "expand":
            expand(args.board, args.patch, args.output)
        else:
            expand_batch(args.project_dir, args.patches, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
