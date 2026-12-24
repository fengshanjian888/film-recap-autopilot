# Changelog

## 7.0.0 (2026-12-24) — Multi-Platform V7.0.0 Release
- **Multi-platform publishing architecture**: replaced platform-specific upload coupling in `v6_pipeline.py publish-album` with a universal `--platform` manifest exporter (`douyin`, `bilibili`, `xiaohongshu`, `wechat-channels`, `kuaishou`, `youtube`, `tiktok`, `short-drama`, `local`) + optional `PUBLISH_ADAPTER` hook.
- **Interactive pre-flight intake (`SKILL.md` Step 0)**: Agents now ask users upfront via clear multi-choice options to select target platform(s), content format & aspect ratio, source acquisition mode, branding/export preference, and hardware acceleration mode.
- **Flexible source video input**: explicitly supports local whole-series / single-file upload, authorized URL fetching, and Agent-assisted compliant/public-domain source discovery (with user confirmation before download).
- **Unified V7.0.0 CLI (`scripts/v7_forge.py`)**: combines all 7 `v6_enhance.py` commands (`sidechain-mix`, `demucs-prep`, `pacing-report`, `score-window`, `export-srt`, `retention-lint`, `jlcut-audio`) with optional Rust `forge-media` acceleration (`FORGE_MEDIA_BIN` or `PATH`, automatic fallback to pure Python/FFmpeg when unavailable).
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
