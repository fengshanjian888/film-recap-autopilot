# 前沿论文与创作者留存科学（RESEARCH & RETENTION SCIENCE）

本手册将 **2024–2026 学术论文（arXiv / CVPR）** 与 **高留存创作者实战复盘（博客 / X 长文）** 中真正可落地的机制提炼为本工作流的升级原则。

---

## 一、前沿学术论文启发

| 论文 / 工作 | 核心发现 | 对本工作流的直接落地 |
|---|---|---|
| **From Shots to Stories: L-Storyboards** (arXiv, 2025) | 把原始视频镜头抽象为统一的中间文本表示（L-Storyboard），再交由 LLM 规划剪辑 | 印证了本仓库 **`v6_scripts.json`（紧凑剧本层）→ `compile`（确定性分镜编译层）** 的双层解耦架构，省 ~99% Token 且零幻觉 |
| **CutClaw: Agentic Hours-Long Video Editing via Music Synchronization** (arXiv:2603.29664) | 用 `Playwriter → Editor → Reviewer` 多智能体闭环，将长视频剪辑与音乐段落切换严格同步 | 将 **文案 → 编译混音 → `pacing-report` + `retention-lint` 审核** 拆成明确阶段，先审再渲 |
| **MVAA: Beat-Aligned Video Editing** (arXiv:2506.18881) | 用单调匹配把视频动作关键帧对齐音乐节拍 | 燃向动漫/高潮蒙太奇段优先对齐 BGM 鼓点/情绪转折，并避免乱切 |
| **ReVi: Recursive Recap Video Generation** (arXiv, 2026) | 提出“先剪后生、严格时限预算、以原片为事实依据”的递归式解说生成闭环 | 原声 `orig` 与画面窗口严格回溯原片 `transcripts/` 与 `shots/`，绝不编造剧情 |
| **LLMVS: Video Summarization with LLMs** (CVPR 2025) | 采用**局部到全局（local-to-global）**注意力评估片段重要性 | 既保留单集高光细节，也用开篇/收尾钩子维护全季因果主线 |
| **AnimeShooter** (arXiv:2506.03126) & **AutoShot** (arXiv:2304.06116) | 指出动画与短视频转场需专门的多镜头层次标注与自适应边界检测 | 动漫解说优先使用更高阈值/自适应检测，过滤 `<0.6s` 闪帧碎片 |

---

## 二、高留存创作者实战心理学（博客 / 社区共识）

### 1. 黄金 3–5 秒钩子（Hook Anatomy）
- **严禁**：`大家好`、`今天带大家看`、`欢迎来到`、片头 Logo、慢空镜渐入。
- **推荐**：*in media res*（直接从冲突中段/反常结果/震撼画面切入），用**反差、具体数字、悬念问句或利益代价**直接打断划走冲动。

### 2. 蔡格尼克效应（Zeigarnik Open Loops / 留钩链条）
人脑对“未完成的悬念”记忆和追看欲远强于已解答的陈述：
- 开头抛大问号 → 中段给**局部小答案**的同时立刻打开**下一个新问号** → 结尾留出情绪余韵或下集引线，避免平铺直叙把所有爽点一次倒光。

### 3. 过山车式节奏（Rhythm Variation > Blind Fast-Cutting）
- 全程 0.5 秒狂切只会让人视觉疲劳；全程 8 秒长镜又会让人划走。
- 高留存节奏是**呼吸交替**：紧迫叙述（`2.0–3.0s`）→ 原声金句/情绪停顿（`3.5–5.0s`）→ 高潮爆发前 **0.5–1.0s 抽空 BGM**。

### 4. 无缝视听桥接（J-cut & L-cut）
- **J-cut（声前画后）**：下一幕的台词/撞击声提前 `0.3–0.6s` 响起，再切入下一幕画面，天然制造期待感，消除生硬硬切。
- **L-cut（画前声后）**：上一幕的台词/余韵延续到下一幕画面前 `0.3–0.8s`，让时空跳跃丝滑连贯。

### 5. 数据复盘两处“断崖”
- **0–5 秒断崖下跌** → 开头钩子不够硬、画面不够抓人；
- **中段突然暴跌** → 该处文案拖沓/废话过多、BGM 断裂或长时间静帧，回查对应时间点做删减与换镜。

---

## 三、本仓库直接可执行的质检命令

```bash
# 1) 渲染前做留存率与剧本结构体检（查弱开头、蔡格尼克尾钩、VO占比、节奏单调性）
python scripts/v6_enhance.py retention-lint --scripts ./templates/v6_scripts.example.json --ep 1

# 2) 广播级侧链避让混音（VO + 自动压低 BGM + -16 LUFS）
python scripts/v6_enhance.py sidechain-mix --vo vo.wav --bgm bgm.mp3 --out mix.wav

# 3) 渲染后做镜头节奏体检（平均镜长、闪切帧、拖沓长镜）
python scripts/v6_enhance.py pacing-report --video output.mp4 --threshold 0.30
```
