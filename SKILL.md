---
name: film-recap-autopilot
description: Ultra-lean, reusable, multi-platform V7.0.1 film, TV & anime recap autopilot workflow (CUDA preflight & deadlock protection, concurrent TTS prefetch, per-episode watchdog, Rust `forge-media` acceleration). Use when the user asks to create original movie/TV/anime commentary episodes, deep-dive film analysis collections, or fixed-length highlight clips for any platform (Douyin, Bilibili, Kuaishou, Xiaohongshu, WeChat Channels, YouTube, TikTok, short-drama platforms, or local export) with minimal LLM token consumption.
---

# Film Recap Autopilot (V7.0.1)

Multi-platform, low-token original movie/TV/anime commentary & recap production workflow. Uses `scripts/v6_pipeline.py` for end-to-end compilation/rendering and **`scripts/v7_forge.py`** as the unified V7.0.0 CLI (combining optional Rust `forge-media` acceleration with all 7 `v6_enhance.py` commands).

---

## Step 0 — Mandatory Pre-Flight Intake Questions (Ask Before Starting!)

Before initializing a workspace or downloading/rendering media, ask the user to confirm their setup using clear multiple-choice questions (skip only items the user already specified):

1. **Target Publishing Platform(s)** *(multi-select)*:
   - `douyin` — 抖音（横/竖屏，标题建议 ≤30 字，封面 3:4 或 16:9）
   - `bilibili` — B站（16:9 横屏为主，支持长标题，封面 16:9 + 4:3）
   - `xiaohongshu` — 小红书（3:4 / 9:16 竖屏，标题 ≤20 字，封面 3:4）
   - `wechat-channels` — 微信视频号（9:16 / 16:9，封面 3:4 或 16:9）
   - `kuaishou` — 快手（9:16 / 16:9，封面 3:4）
   - `youtube` — YouTube / YouTube Shorts（16:9 / 9:16，封面 16:9）
   - `tiktok` — TikTok（9:16 竖屏）
   - `short-drama` — 短剧/影视合集类平台（如各类授权剧集平台，合集连载模式）
   - `local` — 仅本地导出成片、封面与 SRT/剪映草稿（手动发布）

2. **Content Mode & Aspect Ratio**:
   - 原创深度影视解说 / 拉片（16:9 横屏，VO 占比 ≥70%）
   - 竖屏原创解说（9:16 或 3:4，适配移动端信息流）
   - 动漫解说（按 `docs/ANIME_RECAP_GUIDE.md` 适配自适应切点与 OST 避让）
   - 高能纯享拆条（`chaitiao`，固定时长切片，无自定义水印）

3. **Source Video Input Mode** *(flexible — support all three!)*:
   - **本地自带整部剧 / 文件夹**：用户直接提供本地整剧文件夹或单集视频路径，直接导入 `_tv_cache/`
   - **提供合规片源链接**：用户提供公开/授权片源链接，由 Agent 调用 `download` 拉取
   - **由 Agent 协助检索片源**：由 Agent 搜索合规/公版/官方免费授权片源并列出候选清单，经用户确认后再下载

4. **Finishing, Branding & Export Preference**:
   - 干净无水印成片（推荐，适合多平台通用）
   - 自定义频道片尾标识 / 品牌角标（按用户指定文字/样式配置）
   - 同步导出干净 SRT（`export-srt`）方便导入剪映 / CapCut 做二次花字精修

5. **Execution & Hardware Mode**:
   - Rust `forge-media` 加速 + GPU NVENC（推荐，单遍扫描/质检提速 ~2.7×）
   - 纯 Python + GPU（CUDA Whisper + NVENC）
   - 纯 CPU 兼容模式（`--device cpu`，无独显机器可用）

---

## Core Rules (Strictly Follow)

1. **Zero wasteful reads**: Never load full `transcripts/*.json` or `shots/*_scenes.json` into LLM context. Extract compact evenly spaced timeline anchors (~1–2K tokens per episode) and write **one single** compact `v6_scripts.json` per series.
2. **Originality & VO ratio**: For commentary/analysis series, keep voiceover (VO) ratio at **70%+** and write from an independent analytical angle. Run `retention-lint` before rendering.
3. **Platform-aware naming & specs**: Match title length, aspect ratio, and cover ratios to the target platform(s) selected in Step 0 (`docs/NAMING_AND_COMPLIANCE.md`). Never reuse the exact same series title across different accounts.
4. **Clean highlight clips**: Highlight clip (`chaitiao`) outputs stay clean without unnecessary custom watermarks (only crop source edge logos if needed via `--crop-edge`).
5. **Secrets & copyright hygiene**: Never hardcode or commit API keys, personal account IDs, cookies, or copyrighted media. Load credentials strictly from `.env`.

---

## Standard Workflow

1. **Init**:
   `python scripts/v6_pipeline.py init <project_dir> --album "<series_name>" --title "<work_title>" --lang <zh|en|ja|ko>`
2. **Prepare Sources** *(any of the 3 modes from Step 0)*:
   - Local whole-series import: copy/link authorized local videos into `<project_dir>/_tv_cache/tv01.mp4`, `tv02.mp4`, ...
   - URL fetch: run `python scripts/v6_pipeline.py download <project_dir> ...`
   - Agent-assisted search: present compliant/public-domain candidates to the user first, download only after confirmation.
3. **Index**:
   `python scripts/v6_pipeline.py index <project_dir> --cases 1 2 3 --device auto`
   Extract compact anchors from `transcripts/tvNN.json` (10–12 evenly spaced snippets skipping OP/ED).
4. **Write, Lint & Compile**:
   Write `<project_dir>/v6_scripts.json` following `templates/v6_scripts.example.json` and `docs/WRITER_GUIDE.md`.
   Run pre-render retention check:
   `python scripts/v7_forge.py retention-lint --scripts <project_dir>/v6_scripts.json --ep 1`
   Then compile:
   `python scripts/v6_pipeline.py compile <project_dir>`
5. **Render & QA**:
   `python scripts/v6_pipeline.py render-qa <project_dir> --device auto --ep-timeout 600`
   (Automatically runs `<5s` CUDA/cuBLAS/Fish-key preflight, concurrent TTS prefetch via `RECAP_TTS_WORKERS`, and per-episode timeout watchdog.)
   Run fast pacing & physical diagnostics:
   `python scripts/v7_forge.py pacing-report --video <ep.mp4>`
   Verify every episode passes `-16 LUFS`, `TP <= -1.0 dBTP`, `black=0`, `sil=0`. If any episode reports `hcuts>0`, run `scripts/v5_hidden_cut_repair.py`.
6. **Multi-Platform Publish Manifest**:
   `python scripts/v6_pipeline.py publish-album <project_dir> --platform <douyin|bilibili|xiaohongshu|wechat-channels|kuaishou|youtube|tiktok|short-drama|local> --intro "<summary>"`
   Generates `publish_manifest_<platform>.json` ready for manual upload or a user-configured `PUBLISH_ADAPTER`.

---

## References

- `rust/forge-media/` — bundled standalone Rust CLI source (`cargo build --release --manifest-path rust/forge-media/Cargo.toml`; auto-detected by `v7_forge.py` and `v6_enhance.py`)
- `scripts/v7_forge.py` — **V7.0.0 unified entrypoint** (`status`, `scan`, `check`, `vo-lint`, `evidence`, `sub-check`, `tail-tag`, `dedup`, `encode`, `sheet`, `check-env`, `bench` + forwards all 7 `v6_enhance.py` commands)
- `scripts/v6_enhance.py` — `sidechain-mix`, `demucs-prep`, `pacing-report` (Rust-accelerated when `forge-media` is available, with automatic FFmpeg fallback), `score-window`, `export-srt`, `retention-lint`, `jlcut-audio`
- `docs/WORKFLOW_SOP.md` — full CLI flow, flexible source input modes & troubleshooting
- `docs/BGM_LIBRARY_SETUP.md` — BGM library slugs, Whisper models & `.env` setup
- `docs/WRITER_GUIDE.md` — pacing, hook, and orig-clip guidelines
- `docs/AUDIO_AND_BGM_SPEC.md` — TTS, ducking, and subtitle specs
- `docs/NAMING_AND_COMPLIANCE.md` — multi-platform naming & anti-duplication checklist
- `docs/ANIME_RECAP_GUIDE.md` — anime-specific shot detection, OST, pacing & script rules
- `docs/OPEN_SOURCE_ECOSYSTEM.md` — curated GitHub tools/skills to plug in (TransNetV2, Demucs, pyJianYingDraft)
- `docs/RESEARCH_AND_RETENTION_SCIENCE.md` — arXiv/CVPR findings, Zeigarnik loops, J/L-cut bridges & retention-lint
- `CHANGELOG.md` — full V6.0.1 → V6.1 → V7.0.0 changelog
