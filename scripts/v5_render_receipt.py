"""Evidence for resuming native V5 QA from a completed render."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile


def media_identity(path: Path, *, allow_empty: bool = False) -> list[int] | None:
    try:
        info = path.stat()
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode) or not info.st_ino or (not allow_empty and not info.st_size):
        return None
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def digest_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest_json(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def input_context(project: dict, board: Path, case: int, source: dict | None,
                  board_bytes: bytes | None = None) -> dict | None:
    """Bind a render to the static, user-editable inputs read by the builder."""
    if source is None:
        return None
    root = project["project_dir"]
    scripts = Path(__file__).parent
    exclusions = root / "source_exclusions" / f"tv{case:02}.json"
    try:
        try:
            exclusions_hash = digest_file(exclusions)
        except FileNotFoundError:
            exclusions_hash = None
        board_hash = hashlib.sha256(board_bytes).hexdigest() if board_bytes is not None else digest_file(board)
        return {
            "board": board_hash,
            "case": case,
            "scenes": digest_file(root / "shots" / f"tv{case:02}_scenes.json"),
            "exclusions": exclusions_hash,
            "config": digest_file(root / "project_config.json"),
            "effective_config": digest_json(project),
            "source": source,
            "renderer": [digest_file(scripts / name) for name in
                         ("v4_build.py", "v4_region_filters.py", "v4_common.py", "v5_media_review.py", "v5_render_receipt.py")],
        }
    except (OSError, ValueError, TypeError):
        return None


def caption_runtime_paths(project: dict) -> list[Path] | None:
    """Use QA-only resume only when the local word-alignment engine can be identified."""
    model = project["whisper_dir"] / "models--Systran--faster-whisper-small"
    reference = model / "refs" / "main"
    try:
        revision = reference.read_text(encoding="ascii").strip()
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            return None
        snapshot = model / "snapshots" / revision
        if not (snapshot / "model.bin").is_file():
            return None
        result = [reference, *[path for path in snapshot.iterdir() if path.is_file()]]
        root = project["asr_pkg"]
        for package in ("faster_whisper", "ctranslate2"):
            directory = root / package
            metadata = list(root.glob(f"{package}-*.dist-info/METADATA"))
            if not (directory / "__init__.py").is_file() or len(metadata) != 1:
                return None
            result.extend(metadata)
            result.extend(path for path in directory.rglob("*") if path.suffix in (".py", ".pyd", ".dll", ".so"))
        return result
    except (OSError, ValueError):
        return None


def observe_assets(assets: dict | None, files: list[Path] | None, optional: tuple[Path, ...] = ()) -> dict | None:
    """Record source and codec inputs when they are actually consumed."""
    if assets is None or files is None:
        return None
    for path in (*files, *optional):
        key = str(path.absolute())
        identity = media_identity(path, allow_empty=True)
        if identity is None and (path not in optional or path.exists()):
            return None
        if key in assets and identity != assets[key]:
            return None
        assets[key] = identity
    return assets


def assets_match(assets: dict, work: Path) -> bool:
    if not isinstance(assets, dict) or not {str((work / name).absolute()) for name in ("subs.ass", "mix_norm.wav")} <= assets.keys():
        return False
    for name, identity in assets.items():
        if not isinstance(name, str) or not Path(name).is_absolute():
            return False
        path = Path(name)
        if media_identity(path, allow_empty=True) != identity or (identity is None and path.exists()):
            return False
    return True


def add_receipt(manifest: dict, staged: Path, context: dict | None, assets: dict | None, work: Path) -> None:
    if context is None or assets is None or not assets_match(assets, work):
        return
    before = media_identity(staged)
    if before is None:
        return
    try:
        movie_hash = digest_file(staged)
    except OSError:
        return
    if media_identity(staged) == before:
        manifest["render_receipt"] = {
            "version": 1, "context": context, "assets": assets,
            "movie_sha256": movie_hash, "manifest_sha256": digest_json(manifest),
        }


def verify_manifest(manifest: dict, movie: Path, context: dict | None, work: Path) -> dict | None:
    if not isinstance(manifest, dict) or context is None or manifest.get("file") != str(movie):
        return None
    receipt = manifest.get("render_receipt")
    if not isinstance(receipt, dict) or receipt.get("version") != 1 or receipt.get("context") != context:
        return None
    payload = {key: value for key, value in manifest.items() if key != "render_receipt"}
    if receipt.get("manifest_sha256") != digest_json(payload) or not assets_match(receipt.get("assets"), work):
        return None
    return receipt


def save_manifest(path: Path, manifest: dict) -> None:
    """Install the manifest atomically before promoting its completed MP4."""
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        try:
            json.dump(manifest, file, ensure_ascii=False, indent=1, default=str)
            file.flush()
            file.close()
            os.replace(file.name, path)
        finally:
            Path(file.name).unlink(missing_ok=True)
