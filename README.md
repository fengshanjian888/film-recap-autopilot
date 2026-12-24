# Film Recap Autopilot (V6)

一套**低 Token 消耗、可复用、零硬编码**的原创影视解说全自动生产工作流，同时支持：
1. **独立 CLI 流水线**（`scripts/v6_pipeline.py`）：本地完成建项、索引、编译分镜、免费 TTS 配音、GPU 硬件渲染与质检；
2. **AI Agent Skill**（`SKILL.md`）：可直接放入 Antigravity / Codex / Claude Code 的 Skills 目录，让 Agent 按低消耗 SOP 自动跑完全流程。

> **免责声明与合规说明**：本项目仅提供通用视频剪辑、ASR/TTS 编排与质检脚本模板，**不包含任何受版权保护的影视素材、平台账号、Cookie、API 密钥或绕过平台保护的工具**。使用前请确保你拥有对应素材的合法使用/二创授权。

---

## 核心亮点

- **低 Token 消耗（压降约 99%）**：把重复的建项、镜头切点检测、避黑场、原声戏眼穿插、BGM 混音、封面生成与硬指标质检全部收拢到确定性 Python 脚本；大模型只需读极简时间轴锚点，**一次性输出 1 份紧凑的 `v6_scripts.json`**。
- **双形态支持**：
  - **原创深度解说 / 拉片**：旁白（VO）占比严格保持 **70%+**，自动穿插原声戏眼并归零避让 BGM，双色字幕（白/暖金）+ 轻推拉运镜。
  - **高能纯享拆条（`chaitiao`）**：按固定时长（如 `90s`）快速批量切分无水印原片并自动生成竖版合集封面。
- **硬指标自动质检**：每集自动检测时长、响度（`-16 LUFS`）、真峰值（`TP <= -1.0 dBTP`）、黑场（`black=0`）、超长静音（`sil=0`）与镜内隐性切点（`hcuts`）。
- **多语种与多画幅兼容**：通过 `source_lang`（`zh` / `en` / `ja` / `ko` 等）与 `crop_edge_pct` / `crop_y_bias` 适配 `4:3`、`16:9` 及带台标/硬字幕边缘的片源。

---

## 目录结构

```text
film-recap-autopilot/
├── README.md
├── SKILL.md                           # AI Agent 通用 Skill 入口
├── LICENSE                            # MIT
├── .env.example                       # 环境变量模板（请复制为 .env 后填写）
├── requirements.txt
├── docs/
│   ├── WORKFLOW_SOP.md                # 端到端标准作业流程
│   ├── WRITER_GUIDE.md                # V6 紧凑解说稿创作规范
│   ├── AUDIO_AND_BGM_SPEC.md          # 配音、混音与字幕规范
│   └── NAMING_AND_COMPLIANCE.md       # 合集/分集命名规范与防查重建议
├── templates/
│   ├── project_config.example.json    # 通用项目配置模板
│   └── v6_scripts.example.json        # 紧凑解说稿 JSON 样板
└── scripts/
    ├── v6_pipeline.py                 # V6 主控 CLI（init/download/index/compile/render-qa/chaitiao）
    ├── v4_common.py                   # 通用配置加载器
    ├── v4_build.py                    # 单集分镜渲染与混音引擎
    ├── v4_index.py / v4_index_batch.py# 场景切点检测
    ├── v4_transcribe.py               # GPU faster-whisper 转录
    ├── v4_validate_and_align.py       # 词级原声边界对齐
    ├── v4_batch_render.py             # 批量渲染调度
    ├── v4_fix_black.py                # 暗景/黑场自动换镜修复
    ├── v4_qa.py / v5_archive_qa.py    # 物理质检与归档汇总
    ├── v4_detect_hardsub.py / v4_region_filters.py
    └── v5_hidden_cut_repair.py        # 镜内隐性切点修复
```

---

## 快速开始

### 1. 环境准备
- Python `3.10+`
- 系统已安装 `ffmpeg` / `ffprobe`（支持 `h264_nvenc` 更佳，无 GPU 可自动回退）
- 安装 Python 依赖：
```bash
pip install -r requirements.txt
cp .env.example .env
# 在 .env 中填入你的 FISH_AUDIO_API_KEY 与 FISH_VOICE_REFERENCE_ID
```

### 2. 标准 5 步走（原创解说合集）

```bash
# 1) 初始化项目目录
python scripts/v6_pipeline.py init ./workspace/my_drama --album "示例剧名·深度拉片" --title "示例剧名" --lang zh

# 2) 放入授权原片 ./workspace/my_drama/_tv_cache/tv01.mp4 ...（或使用 download 子命令）

# 3) 本地 GPU 转录 + 镜头切点索引
python scripts/v6_pipeline.py index ./workspace/my_drama --cases 1 2 3

# 4) 参考 templates/v6_scripts.example.json 编写 v6_scripts.json，然后编译完整分镜与封面
python scripts/v6_pipeline.py compile ./workspace/my_drama

# 5) 批量配音 + GPU 渲染 + 物理质检
python scripts/v6_pipeline.py render-qa ./workspace/my_drama
```

### 3. 快速纯享拆条

```bash
python scripts/v6_pipeline.py chaitiao ./workspace/my_drama_clips \
  --src ./workspace/my_drama/_tv_cache/tv01.mp4 \
  --start-sec 0 --real-end 5400 --seg-sec 90 \
  --crop-edge 0.10 --cover-subtitle "1分30秒高能纯享" --workers 4
```

---

## 作为 AI Agent Skill 安装

将本仓库目录（或仅 `SKILL.md` + `docs/` + `templates/` + `scripts/`）复制到你的 Agent Skills 目录即可（例如 `~/.gemini/config/skills/film-recap-autopilot/` 或 Codex / Claude Code 的对应目录），之后直接对 Agent 说：
> “用 `film-recap-autopilot` 的 V6 低消耗流程，帮我把 `<原片路径>` 做成一个 12 集的深度拉片解说合集。”

---

## 详细文档

- [WORKFLOW_SOP.md](docs/WORKFLOW_SOP.md) — 端到端标准作业手册
- [BGM_LIBRARY_SETUP.md](docs/BGM_LIBRARY_SETUP.md) — BGM 曲库 slug、Whisper 模型与 `.env` 配置说明（v6.0.1）
- [WRITER_GUIDE.md](docs/WRITER_GUIDE.md) — 解说稿密度、钩子与原声戏眼规范
- [AUDIO_AND_BGM_SPEC.md](docs/AUDIO_AND_BGM_SPEC.md) — 配音、响度与双色字幕标准
- [NAMING_AND_COMPLIANCE.md](docs/NAMING_AND_COMPLIANCE.md) — 命名一致性与防查重检查清单

---

## 更新日志

### v6.0.1（修复反馈问题）
- 补齐 5 个缺失依赖模块：`v5_media_review.py`、`v5_render_receipt.py`、`v5_resume.py`、`v5_hidden_cut_draft.py`、`v5_writer_patch.py`，实测 `import v4_build / v5_archive_qa / v5_hidden_cut_repair / v6_pipeline` 全部零报错；
- 修复 `v4_build.py` 中 `fish_key()` 整文件按第一个 `=` 切割的 Bug，支持标准多行 `.env` 与 `#` 注释；
- `v4_common.py` 自动从 `.env` 读取 `HTTP_PROXY` 与 `FISH_VOICE_REFERENCE_ID`；
- `v6_pipeline.py` 的 `index` / `render-qa` 移除硬编码 `cuda` + `local_files_only=True`，支持 `--device auto|cuda|cpu` 自动平滑回退 CPU `int8`，并新增 `render-qa --force` 强制重渲开关；
- 新增 [BGM_LIBRARY_SETUP.md](docs/BGM_LIBRARY_SETUP.md) 说明 BGM 曲库 slug、`workspace/_whisper_models/` 与可选发布适配器边界。
