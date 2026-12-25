# Film Recap Autopilot (V7.0.1)

一套**低 Token 消耗、跨平台通用、零硬编码**的原创影视/动漫解说全自动生产工作流，同时支持：
1. **独立 CLI 流水线**（`scripts/v6_pipeline.py` + `scripts/v7_forge.py`）：本地完成建项、索引、留存预检、编译分镜、免费 TTS 配音、GPU/CPU 渲染、物理质检与多平台发布清单导出；
2. **AI Agent Skill**（`SKILL.md`）：可直接放入 Antigravity / Codex / Claude Code 的 Skills 目录；开工前自动通过多选题向用户确认**目标发布平台、成片形态、原片获取方式、包装样式与硬件模式**。

> **免责声明与合规说明**：本项目仅提供通用视频剪辑、ASR/TTS 编排、质检与多平台发布清单工具，**不包含任何受版权保护的影视素材、平台账号、Cookie、API 密钥、个人剧目数据或绕过平台保护的脚本**。使用前请确保你拥有对应素材的合法使用/二创授权。

---

## V7.0.0 核心亮点

- **全平台解耦，不绑定单一平台**：原生支持输出适配 **抖音、B站、小红书、微信视频号、快手、YouTube/Shorts、TikTok、各类短剧/合集平台** 或 **纯本地成片/SRT/剪映草稿**，并通过 `publish-album --platform <name>` 生成通用 `publish_manifest_<platform>.json`（可选挂接自定义 `PUBLISH_ADAPTER`）。
- **多种原片导入方式**：支持用户直接拖入本地整部剧/单集文件夹、提供合规片源链接拉取，或由 Agent 协助检索公版/合规片源并经用户确认后再下载。
- **开局交互式提问（`SKILL.md` Step 0）**：Agent 启动任务前会先问清目标平台、画幅与形态、原片来源、包装偏好与本机硬件模式，避免做错规格返工。
- **低 Token 消耗（压降约 99%）**：把建项、切点检测、避黑场、原声戏眼穿插、BGM 混音、封面生成与质检全部收拢到本地脚本；大模型只需读极简时间轴锚点，一次性输出 1 份紧凑的 `v6_scripts.json`。
- **完整整合 V6.1 留存与动漫工具箱 + V7.0.0 可选 Rust 加速**：
  - `scripts/v7_forge.py` 统一入口聚合 `v6_enhance.py` 全部 7 个增强命令（`sidechain-mix`、`demucs-prep`、`pacing-report`、`score-window`、`export-srt`、`retention-lint`、`jlcut-audio`）以及可选的 Rust 单文件 `forge-media` 高速引擎（若配置 `FORGE_MEDIA_BIN` 或置于 `PATH`，单遍体检/扫描可提速约 **2.7×**、质检 JSON 体积缩小约 **92%**；未安装时自动平滑回退纯 Python/FFmpeg）。
- **多形态与多语种支持**：支持横/竖屏原创深度解说（VO 占比 ≥70%）、动漫解说（`ANIME_RECAP_GUIDE.md`）与固定时长高能纯享拆条（`chaitiao`），适配 `zh` / `en` / `ja` / `ko` 等语种。

---

## 目录结构

```text
film-recap-autopilot/
├── README.md
├── SKILL.md                              # AI Agent 通用 Skill 入口（含多平台开局提问）
├── VERSION                               # 7.0.1
├── CHANGELOG.md                          # V6.0.1 → V7.0.0 → V7.0.1 更新日志
├── LICENSE                               # MIT
├── .env.example                          # 环境变量模板（请复制为 .env 后填写）
├── requirements.txt
├── docs/
│   ├── WORKFLOW_SOP.md                   # 端到端标准作业流程（含 3 种片源导入方式）
│   ├── BGM_LIBRARY_SETUP.md              # BGM 曲库 slug、Whisper 模型与 .env 配置说明
│   ├── WRITER_GUIDE.md                   # 紧凑解说稿创作规范
│   ├── AUDIO_AND_BGM_SPEC.md             # 配音、响度与双色字幕规范
│   ├── NAMING_AND_COMPLIANCE.md          # 多平台命名规范与防查重建议
│   ├── ANIME_RECAP_GUIDE.md              # 动漫解说专项适配指南（画面/BGM/文案/节奏）
│   ├── OPEN_SOURCE_ECOSYSTEM.md          # GitHub 影视/动漫解说生态雷达
│   └── RESEARCH_AND_RETENTION_SCIENCE.md # 前沿论文（arXiv/CVPR）与创作者留存科学
├── templates/
│   ├── project_config.example.json       # 通用项目配置模板
│   └── v6_scripts.example.json           # 紧凑解说稿 JSON 样板
├── rust/
│   └── forge-media/                      # V7.0.0 Rust 高速单文件 CLI 源码（scan/check/vo-lint/evidence/sub-check/tail-tag/dedup/encode/sheet/bench）
└── scripts/
    ├── v7_forge.py                       # V7.0.0 统一入口（v6_enhance 7 命令 + 可选 Rust forge-media）
    ├── v6_pipeline.py                    # 主控 CLI（init/download/index/compile/render-qa/chaitiao/publish-album）
    ├── v6_enhance.py                     # 增强工具箱（pacing-report 支持 Rust 加速与自动回退；retention-lint 去重与 AI 套话检查）
    ├── v4_common.py                      # 通用配置加载器
    ├── v4_build.py                       # 单集分镜渲染与混音引擎
    ├── v4_index.py / v4_index_batch.py   # 场景切点检测
    ├── v4_transcribe.py                  # GPU/CPU faster-whisper 转录
    ├── v4_validate_and_align.py          # 词级原声边界对齐
    ├── v4_batch_render.py                # 批量渲染调度
    ├── v4_fix_black.py                   # 暗景/黑场自动换镜修复
    ├── v4_qa.py / v5_archive_qa.py       # 物理质检与归档汇总
    ├── v4_detect_hardsub.py / v4_region_filters.py
    └── v5_hidden_cut_*.py / v5_media_review.py / v5_render_receipt.py / v5_resume.py / v5_writer_patch.py
```

---

## 快速开始

### 1. 环境准备
- Python `3.10+`
- 系统已安装 `ffmpeg` / `ffprobe`（支持 `h264_nvenc` 更佳，无 GPU 可自动回退 CPU）
- **（推荐）编译内置 Rust 加速核心 `forge-media`**（需安装 Rust `1.85+`；编译完 `v7_forge.py` 与 `v6_enhance.py` 会自动发现，零配置生效；不装 Rust 也可全程纯 Python 回退运行）：
```bash
cargo build --release --manifest-path rust/forge-media/Cargo.toml
python scripts/v7_forge.py status
```
- 安装 Python 依赖：
```bash
pip install -r requirements.txt
cp .env.example .env
# 在 .env 中填入你的 FISH_AUDIO_API_KEY 与可选配置
```

### 2. 标准流程（原创解说合集）

```bash
# 1) 初始化项目目录
python scripts/v6_pipeline.py init ./workspace/my_drama --album "示例剧名·深度拉片" --title "示例剧名" --lang zh

# 2) 准备片源（任选其一）：
#    方式 A：将已授权的本地整部剧/单集放入 ./workspace/my_drama/_tv_cache/tv01.mp4 ...
#    方式 B：使用 download 子命令从公开合规链接拉取
#    方式 C：在 Agent 对话中让 Agent 协助检索公版/授权片源并确认后再下载

# 3) 转录 + 镜头切点索引（自动检测 CUDA，无独显自动回退 CPU）
python scripts/v6_pipeline.py index ./workspace/my_drama --cases 1 2 3 --device auto

# 4) 编写 v6_scripts.json 后先跑留存率预检，再编译完整分镜与封面
python scripts/v7_forge.py retention-lint --scripts ./workspace/my_drama/v6_scripts.json --ep 1
python scripts/v6_pipeline.py compile ./workspace/my_drama

# 5) 批量配音 + 渲染 + 物理质检（内置 <5s CUDA 预检、单集超时看门狗与并发 TTS 预取；支持 --device auto|cuda|cpu 与 --force）
python scripts/v6_pipeline.py render-qa ./workspace/my_drama --device auto --ep-timeout 600

# 6) 镜头节奏体检 & 导出多平台发布清单（支持 douyin/bilibili/xiaohongshu/wechat-channels/kuaishou/youtube/tiktok/short-drama/local）
python scripts/v7_forge.py pacing-report --video ./workspace/my_drama_episodes/ep001.mp4
python scripts/v6_pipeline.py publish-album ./workspace/my_drama --platform bilibili --intro "示例合集简介"
```

### 3. 快速纯享拆条

```bash
python scripts/v6_pipeline.py chaitiao ./workspace/my_drama_clips \
  --src ./workspace/my_drama/_tv_cache/tv01.mp4 \
  --start-sec 0 --real-end 5400 --seg-sec 90 \
  --crop-edge 0.10 --cover-subtitle "高能纯享合集" --workers 4
```

---

## 作为 AI Agent Skill 安装

将本仓库目录（或 `SKILL.md` + `docs/` + `templates/` + `scripts/`）复制到你的 Agent Skills 目录即可（例如 `~/.gemini/config/skills/film-recap-autopilot/` 或 Codex / Claude Code 的对应目录），之后直接告诉 Agent 你想做的片子：
> “用 `film-recap-autopilot` 帮我做一套原创影视解说，先问清楚我要发哪个平台和片源方式再开工。”

---

## 详细文档

- [WORKFLOW_SOP.md](docs/WORKFLOW_SOP.md) — 端到端标准作业手册（含 3 种片源方式与多平台导出）
- [BGM_LIBRARY_SETUP.md](docs/BGM_LIBRARY_SETUP.md) — BGM 曲库 slug、Whisper 模型与 `.env` 配置说明
- [WRITER_GUIDE.md](docs/WRITER_GUIDE.md) — 解说稿密度、钩子与原声戏眼规范
- [AUDIO_AND_BGM_SPEC.md](docs/AUDIO_AND_BGM_SPEC.md) — 配音、响度与双色字幕标准
- [NAMING_AND_COMPLIANCE.md](docs/NAMING_AND_COMPLIANCE.md) — 多平台命名规范与防查重检查清单
- [ANIME_RECAP_GUIDE.md](docs/ANIME_RECAP_GUIDE.md) — 动漫解说专项适配指南
- [OPEN_SOURCE_ECOSYSTEM.md](docs/OPEN_SOURCE_ECOSYSTEM.md) — GitHub 开源生态与可插拔工具雷达
- [RESEARCH_AND_RETENTION_SCIENCE.md](docs/RESEARCH_AND_RETENTION_SCIENCE.md) — arXiv / CVPR 论文启发与高留存心理学
- [CHANGELOG.md](CHANGELOG.md) — V6.0.1 → V6.1 → V7.0.0 完整更新日志
