# 端到端标准作业流程（WORKFLOW SOP）

## 1. 准备工作
- 确保本机已安装 Python 3.10+、`ffmpeg` 与 `ffprobe`。
- 复制 `.env.example` 为 `.env`，填入 `FISH_AUDIO_API_KEY` 与可选的 `FISH_VOICE_REFERENCE_ID` / `HTTP_PROXY`。
- 准备已确认授权的原片文件，按 `tv01.mp4`、`tv02.mp4`... 命名放入项目目录的 `_tv_cache/`。

## 2. 建项（`init`）
```bash
python scripts/v6_pipeline.py init ./workspace/demo_project \
  --album "示例剧名·深度拉片" \
  --title "示例剧名" \
  --lang zh
```
按片源情况检查 `project_config.json`：
- 若片源自带边缘台标或黑边，设 `"crop_edge_pct": 0.10`；
- 若片源干净无水印无硬字幕，设 `"crop_edge_pct": 0.0`；
- `4:3` 经典画幅默认按人像安全区裁切为 `16:9`（可调整 `"crop_y_bias": 0.30~0.45`）。

## 3. 转录与镜头切点索引（`index`）
```bash
python scripts/v6_pipeline.py index ./workspace/demo_project --cases 1 2 3
```
脚本会自动调用本地 Whisper（优先 GPU）转写对白，并用 FFmpeg 场景检测输出 `shots/tvNN_scenes.json`。
> **省 Token 技巧**：给大模型读料时，不要直接读取完整的 `transcripts/*.json`；只需用脚本按时间均匀抽取每集 10–12 段极简锚点文本（跳过片头 OP 和片尾 ED）。

## 4. 写紧凑剧本并编译（`compile`）
参考 `templates/v6_scripts.example.json` 一次性写好 `v6_scripts.json`，然后执行：
```bash
python scripts/v6_pipeline.py compile ./workspace/demo_project
```
脚本会自动：
- 选择非黑场、不重复的单场景镜头窗口；
- 穿插原声戏眼（`orig`）并匹配中文字幕；
- 配置情绪化 BGM 与克制转场音效；
- 自动抽取清晰剧照生成竖版合集封面。

## 5. 批量配音渲染与物理质检（`render-qa`）
```bash
python scripts/v6_pipeline.py render-qa ./workspace/demo_project
```
质检硬指标：
- 响度 `-16.0` 至 `-16.3 LUFS`，真峰值 `TP <= -1.0 dBTP`
- 黑场检测 `black=0`、超长静音 `sil=0`
- 如个别集触发镜内隐性切点（`hcuts>0`），可调用 `scripts/v5_hidden_cut_repair.py` 针对单集修补。

## 6. 高能纯享拆条模式（`chaitiao`）
对于需要快速切分固定时长原片片段的场景：
```bash
python scripts/v6_pipeline.py chaitiao ./workspace/demo_clips \
  --src ./workspace/demo_project/_tv_cache/tv01.mp4 \
  --start-sec 0 --real-end 5400 --seg-sec 90 \
  --crop-edge 0.10 --cover-subtitle "1分30秒高能纯享" --workers 4
```
