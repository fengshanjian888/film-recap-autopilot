"""V4 精品影视解说工作流：通用项目配置加载器。

任何新剧项目目录内放置 project_config.json，所有 V4 脚本通过 --project-dir 读取即可跨项目复用。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
for _k in ("ALL_PROXY", "all_proxy"):
    os.environ.pop(_k, None)

DEFAULT_SHARED_ROOT = Path(os.environ.get("RECAP_SHARED_ROOT", str(Path.cwd() / "workspace")))
DEFAULT_ASR_PKG = DEFAULT_SHARED_ROOT / "_asr_pkg"
DEFAULT_WHISPER_DIR = DEFAULT_SHARED_ROOT / "_whisper_models"

_KIT_ROOT = Path(__file__).resolve().parent.parent
_KNOWN_CUDA_SUBDIRS = ("_cuda_runtime/nvidia",)
_KNOWN_ASR_SUBDIRS = ("_asr_pkg",)
_KNOWN_WHISPER_SUBDIRS = ("_whisper_models",)
_KNOWN_SECRETS_SUBFILES = (".env", "_secrets/fish_audio.env", "_secrets/.env")
_FISH_KEY_NAMES = ("FISH_AUDIO_API_KEY", "FISH_API_KEY")
_DLL_HANDLES: list = []
_REGISTERED_DLL_DIRS: set[str] = set()

DEFAULT_VOICE = {
    "engine": "fish",
    "model": "s3-pro-free",
    "reference_id": "YOUR_FISH_VOICE_REFERENCE_ID",
    "speed": 1.05,
    "temperature": 0.7,
    "top_p": 0.7,
}


def _dedupe_existing_dirs(paths: list[Path]) -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []
    for p in paths:
        try:
            rp = p.resolve()
        except OSError:
            continue
        key = str(rp).lower()
        if key not in seen and rp.is_dir():
            seen.add(key)
            out.append(rp)
    return out


def candidate_shared_roots(shared_root: Path | None = None, project_dir: Path | None = None) -> list[Path]:
    """Return candidate shared roots in priority order without requiring RECAP_SHARED_ROOT."""
    cands: list[Path] = []
    env_root = os.environ.get("RECAP_SHARED_ROOT", "").strip()
    if env_root:
        cands.append(Path(env_root))
    if shared_root is not None:
        cands.append(Path(shared_root))
    if project_dir is not None:
        pd = Path(project_dir).resolve()
        cands.extend([pd, pd.parent, pd.parent.parent])
    cands.extend([_KIT_ROOT, _KIT_ROOT / "workspace", DEFAULT_SHARED_ROOT])
    return _dedupe_existing_dirs(cands)


def discover_cuda_bin_dirs(shared_root: Path | None = None, project_dir: Path | None = None) -> list[Path]:
    """Auto-discover nvidia/*/bin directories containing CUDA/cuBLAS runtime DLLs."""
    roots = candidate_shared_roots(shared_root, project_dir)
    found: list[Path] = []
    for root in roots:
        for rel in _KNOWN_CUDA_SUBDIRS:
            nv = root / rel
            if nv.is_dir():
                found.extend(sorted(nv.glob("*/bin")))
        # One-level sibling fallback (fast, no deep recursion)
        for bin_dir in sorted(root.glob("*/_cuda_runtime/nvidia/*/bin")):
            found.append(bin_dir)
    dirs = _dedupe_existing_dirs(found)
    # Prioritize folders containing cublas64_12.dll first
    dirs.sort(key=lambda d: (0 if (d / "cublas64_12.dll").is_file() else 1, str(d)))
    return dirs


def register_cuda_dlls(shared_root: Path | None = None, project_dir: Path | None = None) -> list[Path]:
    """Register discovered CUDA/cuBLAS bin directories via os.add_dll_directory and PATH."""
    dirs = discover_cuda_bin_dirs(shared_root, project_dir)
    cur_path_parts = [p.lower() for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    for folder in dirs:
        key = str(folder).lower()
        if key not in _REGISTERED_DLL_DIRS:
            if hasattr(os, "add_dll_directory"):
                try:
                    _DLL_HANDLES.append(os.add_dll_directory(str(folder)))
                except OSError:
                    pass
            _REGISTERED_DLL_DIRS.add(key)
        if key not in cur_path_parts:
            os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
            cur_path_parts.insert(0, key)
    return dirs


def discover_shared_path(
    explicit: str | Path | None,
    known_rels: tuple[str, ...],
    shared_root: Path | None = None,
    project_dir: Path | None = None,
    *,
    is_file: bool = False,
    must_contain: str | None = None,
) -> Path:
    """Resolve an ASR package, Whisper cache, or secrets .env path from config or sibling dirs."""
    def _ok(cand: Path) -> bool:
        if is_file:
            return cand.is_file()
        if not cand.is_dir():
            return False
        return True if not must_contain else (cand / must_contain).exists()

    if explicit:
        ep = Path(explicit)
        if _ok(ep):
            return ep
    for root in candidate_shared_roots(shared_root, project_dir):
        for rel in known_rels:
            cand = root / rel
            if _ok(cand):
                return cand
        if not is_file:
            base_name = Path(known_rels[0]).name
            for cand in sorted(root.glob(f"*/{base_name}")):
                if _ok(cand):
                    return cand
    return Path(explicit) if explicit else (DEFAULT_SHARED_ROOT / known_rels[0])


def read_env_file(env_path: Path | None) -> dict[str, str]:
    env_vars: dict[str, str] = {}
    if env_path is not None and env_path.is_file():
        for _raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            _line = _raw_line.strip()
            if not _line or _line.startswith("#") or "=" not in _line:
                continue
            _k, _v = _line.split("=", 1)
            env_vars[_k.strip()] = _v.strip().strip('"').strip("'")
    return env_vars


def resolve_fish_api_key(
    secrets_env: Path | None = None,
    shared_root: Path | None = None,
    project_dir: Path | None = None,
) -> str:
    """Accept BOTH FISH_AUDIO_API_KEY and FISH_API_KEY from secrets_env, auto-discovered .env, or env."""
    def _valid(val: str) -> str:
        v = (val or "").strip().strip('"').strip("'")
        return v if v and not v.lower().startswith("your_") else ""

    cand_files: list[Path] = []
    if secrets_env is not None:
        cand_files.append(Path(secrets_env))
    for root in candidate_shared_roots(shared_root, project_dir):
        for rel in _KNOWN_SECRETS_SUBFILES:
            cand_files.append(root / rel)

    seen: set[str] = set()
    for f in cand_files:
        if not f.is_file():
            continue
        k = str(f.resolve()).lower()
        if k in seen:
            continue
        seen.add(k)
        parsed = read_env_file(f)
        for name in _FISH_KEY_NAMES:
            val = _valid(parsed.get(name, ""))
            if val:
                return val

    for name in _FISH_KEY_NAMES:
        val = _valid(os.environ.get(name, ""))
        if val:
            return val
    return ""


def load_project(project_dir: str | Path) -> dict:
    pdir = Path(project_dir).resolve()
    cfg_path = pdir / "project_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing project_config.json in {pdir}")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw_shared = Path(raw["shared_root"]) if raw.get("shared_root") else None
    if raw_shared is not None and raw_shared.is_dir():
        shared = raw_shared
    else:
        cands = candidate_shared_roots(raw_shared, pdir)
        shared = cands[0] if cands else (raw_shared or DEFAULT_SHARED_ROOT)
    secrets_env = discover_shared_path(
        raw.get("secrets_env"), _KNOWN_SECRETS_SUBFILES, shared, pdir, is_file=True
    )
    asr_pkg = discover_shared_path(
        raw.get("asr_pkg"), _KNOWN_ASR_SUBDIRS, shared, pdir, must_contain="faster_whisper"
    )
    whisper_dir = discover_shared_path(
        raw.get("whisper_dir"),
        _KNOWN_WHISPER_SUBDIRS,
        shared,
        pdir,
        must_contain="models--Systran--faster-whisper-small",
    )
    env_vars = read_env_file(secrets_env)
    album = raw["album"]
    out_dir = Path(raw.get("out_dir", str(shared / f"{album}_分集_V4")))
    hardsub_raw = raw.get("hardsub_cleanup")
    hardsub_cfg = None
    if isinstance(hardsub_raw, dict):
        hardsub_cfg = hardsub_raw
    elif isinstance(hardsub_raw, str) and hardsub_raw.strip():
        hp = Path(hardsub_raw)
        if not hp.is_absolute():
            hp = pdir / hp
        if hp.is_file():
            hardsub_cfg = json.loads(hp.read_text(encoding="utf-8"))
    voice_cfg = dict(raw.get("voice", dict(DEFAULT_VOICE)))
    if not voice_cfg.get("reference_id") or str(voice_cfg.get("reference_id")).startswith("YOUR_"):
        ref_env = env_vars.get("FISH_VOICE_REFERENCE_ID") or os.environ.get("FISH_VOICE_REFERENCE_ID", "")
        if ref_env and not ref_env.startswith("your_"):
            voice_cfg["reference_id"] = ref_env
    proxy = raw.get("proxy") or env_vars.get("HTTP_PROXY") or os.environ.get("HTTP_PROXY", "")
    if proxy:
        os.environ.setdefault("HTTP_PROXY", proxy)
        os.environ.setdefault("HTTPS_PROXY", proxy)
    return {
        "album": album,
        "project_dir": pdir,
        "out_dir": out_dir,
        "shared_root": shared,
        "bgm_lib": Path(raw.get("bgm_lib", str(shared / "_bgm_library"))),
        "secrets_env": secrets_env,
        "asr_pkg": asr_pkg,
        "whisper_dir": whisper_dir,
        "targets_file": pdir / raw.get("targets_file", "v4_targets.json"),
        "cover_image": Path(raw["cover_image"]) if raw.get("cover_image") else None,
        "crop_y_bias": float(raw.get("crop_y_bias", 0.30)),
        "crop_edge_pct": float(raw.get("crop_edge_pct", 0.0)),
        "hardsub_cleanup": hardsub_cfg,
        "source_lang": raw.get("source_lang", "en"),
        "proxy": proxy,
        "voice": voice_cfg,
        "waves": raw.get("waves", {}),
        "publish_title_suffix": raw.get("publish_title_suffix", "").strip(),
        "album_id": raw.get("album_id", ""),
    }


def load_targets(proj: dict) -> list[dict]:
    tf = proj["targets_file"]
    if not tf.is_file():
        raise FileNotFoundError(f"Missing targets file: {tf}")
    data = json.loads(tf.read_text(encoding="utf-8"))
    return data["targets"] if isinstance(data, dict) and "targets" in data else list(data)


def publish_title(proj: dict, title: str) -> str:
    suffix = proj.get("publish_title_suffix", "")
    return f"{title} {suffix}" if suffix and not title.endswith(f" {suffix}") else title


def wave_case_range(proj: dict, wave: int) -> tuple[int, int]:
    waves = proj.get("waves") or {}
    if str(wave) in waves:
        r = waves[str(wave)]
        return int(r[0]), int(r[1])
    # 自动按总 case 数平均分成 4 波
    targets = load_targets(proj)
    cids = sorted({int(x["case_id"]) for x in targets})
    n = len(cids)
    chunk = max(1, (n + 3) // 4)
    lo = (wave - 1) * chunk
    hi = min(n - 1, wave * chunk - 1)
    if lo >= n:
        return 10**9, 10**9
    return cids[lo], cids[hi]
