# Changelog

## 7.0.1 (2026-12-25) — Stability, Deadlock Prevention & Concurrent TTS Prefetch
- **Eliminated silent CUDA/Whisper native deadlock**: added `<5s` `_preflight_render_qa()` gate in `v6_pipeline.py` (checks `ffmpeg`/`ffprobe`, Fish API key, `cublas64_12.dll` on Windows, and runs a `0.3s` silent-audio `.transcribe()` probe before EP001) + `safe_align()` (discards broken CUDA handles and falls back cleanly to CPU `int8` under `--device auto`). Added `--device {auto,cuda,cpu}` to `render-qa`.
- **Automatic CUDA DLL & shared-root discovery (`v4_common.py`)**: added `candidate_shared_roots()`, `discover_cuda_bin_dirs()`, `register_cuda_dlls()` (prioritizing `cublas64_12.dll`), `discover_shared_path()`, and `resolve_fish_api_key()` (supports both `FISH_AUDIO_API_KEY` and `FISH_API_KEY`, ignores `your_*` placeholders, and propagates `project_config.json["proxy"]`).
- **Finite timeouts & per-episode watchdog**: added finite `subprocess` timeouts across `v4_build.py` (`300s` ffmpeg, `20s/90s/110s` TTS), `v4_batch_render.py` (`300s` + `--ep-timeout` default `600s` watchdog flushing JSON report before exit `124`), `v4_qa.py` (`300s`), and `v6_pipeline.py` (`30s`–`900s`).
- **Bounded concurrent TTS prefetch (`v4_build.py`)**: added `prefetch_vo_tts()` (`RECAP_TTS_WORKERS`, default `2`, clamped `1..3`) with atomic `uuid4` temp files + `os.replace` (~35–40% faster uncached batch rendering).
- **Fixed `v5_archive_qa.py` output dir collision**: moved archive QA output to `proj.parent / "_qa_archive" / f"{proj.name}_{ts}"` so archive QA is no longer rejected for residing inside the active project directory.

## 7.0.0 (2026-12-24) — Multi-Platform V7.0.0 Release
- **Multi-platform publishing architecture**: replaced platform-specific upload coupling in `v6_pipeline.py publish-album` with a universal `--platform` manifest exporter (`douyin`, `bilibili`, `xiaohongshu`, `wechat-channels`, `kuaishou`, `youtube`, `tiktok`, `short-drama`, `local`) + optional `PUBLISH_ADAPTER` hook.
- **Interactive pre-flight intake (`SKILL.md` Step 0)**: Agents now ask users upfront via clear multi-choice options to select target platform(s), content format & aspect ratio, source acquisition mode, branding/export preference, and hardware acceleration mode.
- **Flexible source video input**: explicitly supports local whole-series / single-file upload, authorized URL fetching, and Agent-assisted compliant/public-domain source discovery (with user confirmation before download).
- **Bundled Rust accelerator source (`rust/forge-media/`)**: standalone zero-warning Rust crate (`scan`, `check`, `vo-lint`, `evidence`, `sub-check`, customizable `tail-tag`, `dedup`, strict `u128` `--max-mb` NVENC `encode`, pure-Rust `sheet`, BOM/multiline-safe `check-env`, `bench`). Build in one command (`cargo build --release --manifest-path rust/forge-media/Cargo.toml`); `v7_forge.py` and `v6_enhance.py` auto-detect it with seamless Python/FFmpeg fallback.
- **Unified V7.0.0 CLI (`scripts/v7_forge.py`)**: combines all 7 `v6_enhance.py` commands (`sidechain-mix`, `demucs-prep`, `pacing-report`, `score-window`, `export-srt`, `retention-lint`, `jlcut-audio`) with `rust/forge-media`.
- **Upgraded `scripts/v6_enhance.py`**:
  - `pacing-report`: auto-accelerates via `forge-media scan` when available (with JSON error-safe fallback to FFmpeg and explicit `"engine"` field), adding loudness/black/freeze/dead-air/hidden-cut metrics.
  - `retention-lint`: retains all retention-psychology checks (`hook_not_vo`, `weak_hook_cliche`, `hook_tension`, `vo_ratio_low < 70%`, `short_episode < 75s`, Zeigarnik `open_loop`, `flat_rhythm`), plus UTF-8 BOM-safe loading, `duplicate_vo` detection, and `ai_cliches` tips.
  - `export-srt`: reserves prefix width for `[原声] ` lines so exported SRT stays within `--max-chars`.
- **Full V6.1 inclusion**: includes `docs/ANIME_RECAP_GUIDE.md`, `docs/OPEN_SOURCE_ECOSYSTEM.md`, and `docs/RESEARCH_AND_RETENTION_SCIENCE.md`.

## 6.0.1 (2026-12-24)
- Bundled 5 missing V5 modules: `v5_media_review.py`, `v5_render_receipt.py`, `v5_resume.py`, `v5_hidden_cut_draft.py`, `v5_writer_patch.py`.
- Fixed multiline `.env` parsing in `v4_build.py` `fish_key()`.
- Auto-loaded `HTTP_PROXY` and `FISH_VOICE_REFERENCE_ID` in `v4_common.py`.
- Added `--device auto|cuda|cpu` fallback, `--local-only`, and `render-qa --force` in `v6_pipeline.py`.
- Added `docs/BGM_LIBRARY_SETUP.md`.
