# 端到端标准作业流程（WORKFLOW SOP · V7.0.0）

## 0. 开工前确认（多平台与片源方式）
启动新项目前先明确以下 4 项（若使用 AI Agent Skill，Agent 会主动以多选题形式向你确认）：
1. **目标发布平台**：抖音 / B站 / 小红书 / 微信视频号 / 快手 / YouTube / TikTok / 短剧合集平台 / 仅本地导出成片与剪映草稿；
2. **成片形态与画幅**：16:9 横屏深度解说 / 9:16 或 3:4 竖屏解说 / 动漫解说 / 固定时长高能纯享拆条；
3. **原片获取方式**：本地自带整部剧或单集文件 / 提供公开合规链接拉取 / 由 Agent 协助检索合规或公版片源并确认后下载；
4. **硬件与加速模式**：可选 Rust `forge-media` + GPU NVENC / 纯 Python + GPU / 纯 CPU（`--device cpu`）。

## 1. 准备工作
- 确保本机已安装 Python 3.10+、`ffmpeg` 与 `ffprobe`。
- 复制 `.env.example` 为 `.env`，填入 `FISH_AUDIO_API_KEY` 与可选的 `FISH_VOICE_REFERENCE_ID` / `HTTP_PROXY` / `FORGE_MEDIA_BIN` / `PUBLISH_ADAPTER`。
- 按 `docs/BGM_LIBRARY_SETUP.md` 准备好本地免版权 BGM 曲库。

## 2. 建项与准备片源（支持 3 种方式）
```bash
python scripts/v6_pipeline.py init ./workspace/demo_project \
  --album "示例剧名·深度拉片" \
  --title "示例剧名" \
  --lang zh
```
按你选择的方式导入已授权原片至 `./workspace/demo_project/_tv_cache/`：
- **方式 A（本地整剧/单集导入）**：直接把本地整部剧或单集文件按 `tv01.mp4`、`tv02.mp4`... 命名放入 `_tv_cache/`；
- **方式 B（合规链接拉取）**：在 `init` 或 `download` 传入公开合规源标识/链接执行自动拉取；
- **方式 C（Agent 协助检索）**：让 Agent 先检索公版/官方免费授权片源并列清单，经你确认后再下载入库。

按片源情况检查 `project_config.json`：
- 若片源自带边缘台标或黑边，设 `"crop_edge_pct": 0.10`（动漫片源建议 `0.00–0.06`）；
- 若片源干净无水印无硬字幕，设 `"crop_edge_pct": 0.0`；
- `4:3` 经典画幅默认按人像安全区裁切为 `16:9`（可调整 `"crop_y_bias": 0.30~0.45`）。

## 3. 转录与镜头切点索引（`index`）
```bash
python scripts/v6_pipeline.py index ./workspace/demo_project --cases 1 2 3 --device auto
```
脚本会自动调用本地 Whisper（优先 GPU，无 CUDA 自动回退 CPU），并用 FFmpeg 场景检测输出 `shots/tvNN_scenes.json`。
> **省 Token 技巧**：给大模型读料时，不要直接读取完整的 `transcripts/*.json`；只需按时间均匀抽取每集 10–12 段极简锚点文本（跳过片头 OP 和片尾 ED）。

## 4. 写紧凑剧本、留存预检与编译（`retention-lint` + `compile`）
参考 `templates/v6_scripts.example.json` 一次性写好 `v6_scripts.json`，先跑 0 成本留存预检，再编译：
```bash
python scripts/v7_forge.py retention-lint --scripts ./workspace/demo_project/v6_scripts.json --ep 1
python scripts/v6_pipeline.py compile ./workspace/demo_project
```
脚本会自动选择非黑场单场景镜头、穿插原声戏眼（`orig`）并匹配中文字幕、配置情绪 BGM 与封面。

## 5. 批量配音渲染与物理质检（`render-qa` + `pacing-report`）
```bash
python scripts/v6_pipeline.py render-qa ./workspace/demo_project
python scripts/v7_forge.py pacing-report --video ./workspace/demo_project_episodes/ep001.mp4
```
质检硬指标：
- 响度 `-16.0` 至 `-16.3 LUFS`（或按目标平台调整），真峰值 `TP <= -1.0 dBTP`
- 黑场检测 `black=0`、超长静音 `sil=0`
- 如个别集触发镜内隐性切点（`hcuts>0`），可调用 `scripts/v5_hidden_cut_repair.py` 针对单集修补。
- 如需导入剪映/CapCut 做二次花字包装，运行 `python scripts/v7_forge.py export-srt --scripts ./workspace/demo_project/v6_scripts.json --ep 1 --out ep001.srt`。

## 6. 导出多平台发布清单（`publish-album`）
```bash
python scripts/v6_pipeline.py publish-album ./workspace/demo_project \
  --platform douyin \
  --intro "示例合集简介"
```
可选 `--platform`：`douyin`、`bilibili`、`xiaohongshu`、`wechat-channels`、`kuaishou`、`youtube`、`tiktok`、`short-drama`、`local`。命令会在项目目录生成 `publish_manifest_<platform>.json`；如果你在 `.env` 配置了自定义的 `PUBLISH_ADAPTER` 脚本路径，会自动把清单路径传给适配器执行上传。

## 7. 高能纯享拆条模式（`chaitiao`）
对于需要快速切分固定时长原片片段的场景：
```bash
python scripts/v6_pipeline.py chaitiao ./workspace/demo_clips \
  --src ./workspace/demo_project/_tv_cache/tv01.mp4 \
  --start-sec 0 --real-end 5400 --seg-sec 90 \
  --crop-edge 0.10 --cover-subtitle "高能纯享合集" --workers 4
```
