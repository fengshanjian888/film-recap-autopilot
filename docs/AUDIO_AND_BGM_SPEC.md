# 声音、混音与字幕规范（AUDIO & BGM SPEC）

## 1. 配音引擎配置（支持免费档）

在 `project_config.json` 中配置：

```json
"voice": {
  "engine": "fish",
  "model": "s3-pro-free",
  "reference_id": "YOUR_FISH_VOICE_REFERENCE_ID",
  "speed": 1.05,
  "temperature": 0.7,
  "top_p": 0.7
}
```

- 密钥统一放在项目根目录 `.env` 的 `FISH_AUDIO_API_KEY`，严禁写进代码或提交到 Git。
- 流水线内置礼貌请求间隔、指数退避重试与 SHA-1 语音缓存，避免重复计费或限流中断。

## 2. 混音与避让标准
- **成片目标响度**：`-16.0` 至 `-16.3 LUFS`；
- **真峰值上限**：`TP <= -1.0 dBTP`（如个别瞬态爆音可做无损视频流限幅）；
- **原声避让**：切入 `orig` 原声片段时，BGM 增益自动归零（`0.0`），并做 `100ms / 150ms` 淡入淡出，杜绝老片配乐与 BGM 打架。

## 3. 字幕排版
- 白/暖金双色字幕区分旁白与原声/重点；
- 单条中文字幕建议 ≤ 16 字；
- 自动清洗段首停顿用省略号，保证“配音有气口、字幕干净清爽”。
