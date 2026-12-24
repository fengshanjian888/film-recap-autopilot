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

DEFAULT_VOICE = {
    "engine": "fish",
    "model": "s3-pro-free",
    "reference_id": "YOUR_FISH_VOICE_REFERENCE_ID",
    "speed": 1.05,
    "temperature": 0.7,
    "top_p": 0.7,
}


def load_project(project_dir: str | Path) -> dict:
    pdir = Path(project_dir).resolve()
    cfg_path = pdir / "project_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing project_config.json in {pdir}")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    shared = Path(raw.get("shared_root", str(DEFAULT_SHARED_ROOT)))
    secrets_env = Path(raw.get("secrets_env", str(shared / ".env")))
    env_vars: dict[str, str] = {}
    if secrets_env.is_file():
        for _raw_line in secrets_env.read_text(encoding="utf-8").splitlines():
            _line = _raw_line.strip()
            if not _line or _line.startswith("#") or "=" not in _line:
                continue
            _k, _v = _line.split("=", 1)
            env_vars[_k.strip()] = _v.strip().strip('"').strip("'")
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
    return {
        "album": album,
        "project_dir": pdir,
        "out_dir": out_dir,
        "shared_root": shared,
        "bgm_lib": Path(raw.get("bgm_lib", str(shared / "_bgm_library"))),
        "secrets_env": secrets_env,
        "asr_pkg": Path(raw.get("asr_pkg", str(DEFAULT_ASR_PKG))),
        "whisper_dir": Path(raw.get("whisper_dir", str(DEFAULT_WHISPER_DIR))),
        "targets_file": pdir / raw.get("targets_file", "v4_targets.json"),
        "cover_image": Path(raw["cover_image"]) if raw.get("cover_image") else None,
        "crop_y_bias": float(raw.get("crop_y_bias", 0.30)),
        "crop_edge_pct": float(raw.get("crop_edge_pct", 0.0)),
        "hardsub_cleanup": hardsub_cfg,
        "source_lang": raw.get("source_lang", "en"),
        "proxy": raw.get("proxy") or env_vars.get("HTTP_PROXY") or os.environ.get("HTTP_PROXY", ""),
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
