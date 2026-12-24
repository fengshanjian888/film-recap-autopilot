# GitHub 影视 / 动漫解说开源生态雷达（OPEN SOURCE ECOSYSTEM）

整理自 GitHub 上已验证、可与本工作流无缝拼接的优秀开源项目、Skill 与脚本，按 **画面 / BGM 与音频 / 文案 / 节奏与工程化** 四大维度分类。

---

## 1. 一站式影视 / 动漫解说工作流与 Skill

| 项目 | 核心能力 | 适合什么时候参考 / 接入 |
|---|---|---|
| [`linyqh/NarratoAI`](https://github.com/linyqh/NarratoAI) | LLM 写稿 + 多引擎 TTS/ASR + Streamlit/Docker 一站式解说 | 需要可视化 WebUI 或多人协作部署时 |
| [`jianjieyiban/JJYB_AI_VideoAutoCut`](https://github.com/jianjieyiban/JJYB_AI_VideoAutoCut) | 集成 TransNetV2 智能分镜、12 类题材（含影视解说/动漫解说/短剧漫剪）、剪映草稿导出 | 想把本流程拓展到动漫/漫剪多题材风格模板时 |
| [`zcbacxc/movie-narrator`](https://github.com/zcbacxc/movie-narrator) | PySceneDetect 分镜 + 多视角解说词 + 自动配乐与双语字幕 | 需要多叙事视角（全知/角色视角）与多语种输出时 |
| [`kajisho5/ffmpeg-skill`](https://github.com/kajisho5/ffmpeg-skill) | 40+ 个类型化 FFmpeg 本地剪辑工具（裁切、字幕、重构图、响度归一） | 想让编码 Agent 稳定调用原子 FFmpeg 工具时 |
| [`kajisho5/audio-production-skill`](https://github.com/kajisho5/audio-production-skill) | 确定性音频处理图 Skill（配合 `ffmpeg-skill` 做多轨混音） | 需要复杂多轨混音自动化时 |
| [`zenstory-ai/video-recap-skills`](https://github.com/zenstory-ai/video-recap-skills) | 模块化视频解说 Agent Skill 集合 | 想按模块拆分剪辑/质检/导出 Agent 时 |

---

## 2. 画面与分镜增强（Visuals & Shot Detection）

- **[`soCzech/TransNetV2`](https://github.com/soCzech/TransNetV2)**：深度学习镜头边界检测模型。对**渐变叠化、暗景切换、动漫闪白/作画爆破**的识别准确率显著高于单阈值 FFmpeg 场景检测。
- **[`Breakthrough/PySceneDetect`](https://github.com/Breakthrough/PySceneDetect)**：`AdaptiveDetector` 自适应阈值分镜，非常适合**高对比度动漫画面**与老电影亮度漂移。
- **本仓库新增**：`scripts/v6_enhance.py score-window` — 用 FFmpeg `signalstats` 零依赖预筛暗场/过曝/空镜窗口。

---

## 3. BGM、人声分离与广播级混音（Audio & BGM）

- **[`facebookresearch/demucs`](https://github.com/facebookresearch/demucs)**：Meta 开源音源分离模型（`htdemucs`）。当你想保留原片高能对白（`orig`）但**原片自带很吵的旧配乐**时，先用 Demucs 剥离纯净人声轨，彻底根除“两首 BGM 打架”。
- **[`Korzgun/shortform-audio-kit`](https://github.com/Korzgun/shortform-audio-kit)**：零依赖 Python + FFmpeg 三层广播级混音思路（VO 人声层 + sidechain 自动避让 BGM 层 + 卡点 SFX 层）。
- **本仓库新增**：
  - `scripts/v6_enhance.py sidechain-mix` — 直接可用的 FFmpeg `sidechaincompress` + `-16 LUFS` 混音器；
  - `scripts/v6_enhance.py demucs-prep` — 一键调用本机 `demucs` 提取纯净人声轨。

---

## 4. 节奏、字幕与剪映二次精修（Pacing & Finishing）

- **[`aoguai/pyJianYingDraft`](https://github.com/aoguai/pyJianYingDraft)**：用 Python 程序化生成剪映 / CapCut 草稿（`draft_content.json`）。自动化粗剪出片后，可一键导入剪映做花字、转场与精调。
- **本仓库新增**：
  - `scripts/v6_enhance.py pacing-report` — 确定性诊断平均镜长（ASL）、闪切帧（`<0.6s`）、拖沓长镜（`>5.5s`）与每分钟切点数；
  - `scripts/v6_enhance.py export-srt` — 将紧凑 `v6_scripts.json` 直接导出为 ≤16 字/行的干净 SRT 字幕草稿，方便导入剪映精修。
