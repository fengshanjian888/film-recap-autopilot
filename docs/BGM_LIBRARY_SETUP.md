# BGM 曲库与本地依赖准备指南（v6.0.1）

由于版权原因，本开源仓库**不随包附带任何音频文件或模型权重**。请按下面 3 步快速补齐本地资源即可完整跑通 `index` → `compile` → `render-qa`。

---

## 1. BGM 曲库（`workspace/_bgm_library/`）

`v6_pipeline.py` 会按情绪（`mood`）自动引用以下 6 个常用无版权曲目 slug。请将你合法获取的免版权音乐（`.mp3` 或 `.wav`）按对应文件名放入 `workspace/_bgm_library/`：

| 情绪 `mood` | 文件名 slug（支持 `.mp3` / `.wav`） | 风格建议 |
|---|---|---|
| `warm` | `drama_nostalgic_piano.mp3` | 温暖怀旧钢琴 |
| `emotional` | `drama_emotional_blockbuster.mp3` | 情感推进弦乐 / 催泪氛围 |
| `tense` | `suspense_driving_concern.mp3` | 悬疑紧迫脉冲 / 暗战推进 |
| `tense` | `suspense_hidden_truth.mp3` | 低沉悬疑铺底 / 阴谋揭秘 |
| `warm` / `light` | `western_nomadic_sunset.mp3` | 舒缓木吉他 / 时代余韵 |
| `light` | `western_still_pickin.mp3` | 轻快日常拨弦 |

> **提示**：你也可以直接修改 `scripts/v6_pipeline.py` 顶部的 `MOOD_BGM` 字典，换成你自己曲库里的文件名；若同一曲目重复用在不同位置，只要确保目录内存在同名文件即可。

---

## 2. Whisper 模型（`workspace/_whisper_models/`）

- `v6.0.1` 已移除硬编码的 `local_files_only=True` 与强绑定 `cuda`：
  - **有 NVIDIA 显卡**：自动优先使用 `cuda + float16`；
  - **无显卡 / CUDA 不可用**：自动平滑回退到 `cpu + int8`。
- 若你本机已有 HuggingFace 缓存（如 `models--Systran--faster-whisper-small`），直接复制到 `workspace/_whisper_models/` 即可离线秒加载。

---

## 3. `.env` 配置（v6.0.1 已修复多行解析）

`v6.0.1` 已修复早期 `fish_key()` 整文件按第一个 `=` 切割的 Bug，现在支持标准多行 `.env` 与 `#` 注释，并自动读取 `HTTP_PROXY` 和 `FISH_VOICE_REFERENCE_ID`：

```env
FISH_AUDIO_API_KEY=你的真实Key
FISH_VOICE_REFERENCE_ID=你的音色ID
RECAP_SHARED_ROOT=./workspace
HTTP_PROXY=
```

---

## 4. 可选：`publish-album` 发布适配器说明

不同创作者使用的发布平台、浏览器与登录态各不相同，因此本开源核心**不包含任何平台专属上传/替换脚本或账号域名**。完成 `render-qa` 后，成品 `.mp4` 与封面会自动输出到 `out_dir`，可自由对接你自己的上传工具或手动发布。
