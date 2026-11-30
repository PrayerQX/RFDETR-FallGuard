# 人工审核与AI辅助事项：逐步操作清单

初版日期：2026-09-26；AI辅助结果更新：2026-10-18。项目根目录：`C:\Users\27250\Documents\RFDETR-FallGuard`。

**2026-10-22 工程更新：** 已修复在线关键帧人物/时序绑定、视频结束收尾、界面配置与输出
隔离，并提供 `scripts/check_project.py`。运行该脚本可查看主标注目录与开发快照的当前
差异；脚本不会替你选择标签、确认边界或签认发布。先根据差异核对权威版本，再继续下文
的正式实验步骤。旧实验输出保留，新实现请使用新的输出目录。

**同日后续工程更新：** S1—S3 的 123 段视频已按当前在线跟踪/事件规则重建 176 条候选
关键帧，保存到 `artifacts/improvements-20261022/remaining/corrected-candidates`。
其中 93 条缺少至少一个时段，页面与语义输入会如实标出。新的复核页生成入口是
`scripts/build_candidate_review.py`；已有人工记录与旧工作台均保留，笔记不会自动合并。
Nano/Small 的 16 组真实耗时配置也已跑通；这些工作不需要人工确认标签。
重建候选的本地 Qwen 检查已全部完成，176/176 返回有效结构，结果与新版页面位于
`artifacts/improvements-20261022/remaining/qwen-corrected` 和
`artifacts/improvements-20261022/remaining/review-current/review.html`。模型判断不是人工真值，
后续核对时请使用与本批图片哈希对应的页面，避免沿用旧图的笔记。

**最新已签开发集四组对照：** [2026-11-30 的 76 段正式视频级结果](../artifacts/development-ablation-20261130/RESULTS.md)记录检测、跟踪、时序、完整级联在同一已签范围的逐段结果、耗时和显存。独立外部首测仍单独报告。历史 [1080 Ti 上的 123 段 Small、176 条 Qwen 候选、短训练、消融及演示结果](../artifacts/full-rerun-1080ti-20261018/RESULTS.md)属于开发集探索性对照，不代替本轮正式结果。

**固定候选 Qwen 门控消融：** [同日的 90 条完整三视图候选成对回放](../artifacts/qwen-gate-ablation-20261130/RESULTS.md)单独记录 Qwen 开关对 76 段视频判定的影响；60 条三视图不完整候选及端到端速度不在该对照口径内。

**Small/Nano 完整级联对照：** [同日已签 76 段逐段结果](../artifacts/nano-small-signed-20261130/RESULTS.md)显示两组视频级 F1 均为 88.24%，误报视频有两段不同；[主体隔离资格核对](../artifacts/nano-small-signed-20261130/subject-isolation-audit.md)说明当前按主体拆表不能充当从未参与调参的留一主体测试。

**论文与演示交付包：** [统一实验表、开销表、误报案例、论文草稿、对照图和当前配置验收单](../artifacts/final-delivery-20261130/README.md)已生成。真实模型 HTTP 的跌倒、非跌倒、空输入用例通过；论文主张核验与浏览器视觉签收仍由人完成。

**1080 Ti 环境已验证：** [独立环境与三阶段实测](1080ti_validation_20261018.md) 记录 CUDA、Small 视频和 Qwen 三图候选全部通过的结果，可直接使用工程产物；判断与标签仍按下文人工审核。

**Small 短训练也已通过：** [训练与检查点报告](1080ti_training_validation_20261018.md) 包含 2 轮训练、验证损失、显存、耗时及检查点回读一致性。全量正式实验尚未完成。

**AI 辅助标签草稿的探索性对照：** [1080 Ti 上的 S1–S3 结果](ai_draft_exploratory_1080ti_20261018.md) 记录 123 段 Small 时序候选、30 条 Qwen 三图复核、草稿分组差异、耗时显存和优先人工复核清单。它不属于已签认的正式准确率。

**本轮完整草稿试跑：** [123 段、176 条候选的结果](ai_draft_full_round_1080ti_20261018.md) 已包含全部 Small 高召回时序候选的 Qwen 复核、视频级告警对照、1080 Ti 在线联调和完整审核工作台。视频草稿已有 45 段新增人工确认；现在用 [更新后的工作台](../artifacts/ai-draft-full-1080ti-20261018/review-full.html) 与 [当前16段模型/人工分歧清单](../artifacts/ai-assistance/20261018-human-confirmation/remaining-video-disagreements.csv) 继续检查。旧56段清单保留为试跑时的历史快照，不能再当当前待裁决列表。草稿比例不是正式指标。

**当前先看 [AI辅助结果与人工交接](ai_assistance_results_20261018.md)。** 已完成标注审计、123段开发数据快照、30条候选AI图像初审、复核工作台和人工标签评估入口。AI初标仍需人工确认；本清单后续步骤保留人工操作规范，历史数量和未创建说明以最新结果报告为准。

可直接打开 [更新后的完整复核工作台](../artifacts/ai-draft-full-1080ti-20261018/review-full.html)。S1–S3 的 123 条视频级记录现均标为 `reviewed`；第 33–55、81–102 行仅按用户指定的八个字段更新，没有附加确认字段。开发快照现有 59 条事件：前 102 条视频对应的 41 条已按用户确认同步，其中 40 条有完整选定区间，`subject-2/fall/18` 的正式终点依用户要求留空；其余 18 条仍为原草稿。事件规则版本与正式评分纳入仍需单独处理。S4 已有历史图像/标注材料，独立测试状态须核对解封和调参记录。

本文只列需要人类观察、裁决、确定交付要求或线下协作的工作。建表、提帧、校验、格式转换、跑实验、统计、修改代码和整理提交都可以交给 Codex，不要求你手工做。人工标注可由你、同学或指导老师完成；工具可以辅助，但不能把模型输出直接当成人工真值。

## 先看顺序和工作量

| 顺序 | 人工事项 | 现在是否需要 | 完成标准 |
| --- | --- | --- | --- |
| 1 | 确定交付范围和标注规则 | 现在需要 | 留下明确文字记录；跌倒、时间边界、模糊样本规则一致 |
| 2 | 核对 Subjects 1–3 视频级审核记录与真实事件 | 视频记录均标为已审核；正式签认另行处理 | S1 32 段、S2 48 段、S3 43 段，共 123 段；本次45段按指定字段修改 |
| 3 | 审核候选关键帧及其与真值的对应关系 | 现在可做，建议在步骤 2 对应视频标完后做 | 本轮 Small 176 条均有人工处置；历史 Small 16 条、Nano 14 条保留记录 |
| 4 | 裁决争议、签认标签版本 | 标签用于正式实验前需要 | 未解决项明确列出，纳入与排除规则固定，真值版本可追溯 |
| 5 | Subject 4 的独立人工标注 | 当前由调参人员暂缓 | 方案冻结后按约定处理全部 37 段，或交独立人员保管盲标结果 |
| 6 | 真实场景采集和人工验收 | 仅在交付要求包含真实场景/持续监控时需要 | 有允许使用的数据、场景记录和人工验收结论 |
| 7 | 选择项目许可证 | 计划公开授权代码时需要 | 由有权决定的人明确选择；不影响当前实验开展 |

没有固定的“必须标成多少条 fall”要求。完成度取决于覆盖完整、证据充分、争议有记录，而不是准确率高低。

## 0. 文件和工具准备

### 已存在的文件

| 用途 | 绝对位置 |
| --- | --- |
| 当前完成度盘点 | [project_completion_20260926.md](C:/Users/27250/Documents/RFDETR-FallGuard/docs/project_completion_20260926.md) |
| 恢复实验协议 | [gmdcsa24_recovery_cv_v2.yaml](C:/Users/27250/Documents/RFDETR-FallGuard/configs/validation/gmdcsa24_recovery_cv_v2.yaml) |
| 原始视频清单及帧率、帧数、路径 | [manifest.json](C:/Users/27250/Documents/RFDETR-FallGuard/data/processed/gmdcsa24/manifest.json) |
| Small 候选清单：16 条 | [semantic-candidate-manifest.json](C:/Users/27250/Documents/RFDETR-FallGuard/artifacts/semantic/gmdcsa24-recovery-v2-eventwise/semantic-candidate-manifest.json) |
| Nano 候选清单：14 条 | [semantic-candidate-manifest.json](C:/Users/27250/Documents/RFDETR-FallGuard/artifacts/semantic/gmdcsa24-recovery-v2-eventwise-nano/semantic-candidate-manifest.json) |
| 事件匹配与指标说明 | [evaluation_protocol.md](C:/Users/27250/Documents/RFDETR-FallGuard/docs/evaluation_protocol.md) |

原始视频根目录：

```text
C:\Users\27250\Documents\RFDETR-FallGuard\data\raw\gmdcsa24\extracted\ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d
```

其下有 `Subject 1`、`Subject 2`、`Subject 3`、`Subject 4`。实际视频路径 = 上述根目录 + manifest 中的 `relative_path`。例如：

```text
C:\Users\27250\Documents\RFDETR-FallGuard\data\raw\gmdcsa24\extracted\ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d\Subject 1\ADL\01.mp4
```

### 使用什么工具

- **Windows 文件资源管理器**：定位视频与关键帧目录。
- **本地视频播放器**：用于完整观看、暂停、慢放。使用你现有且能打开 MP4 的播放器即可；若时间显示只能到整秒，它只能帮助粗定位，不能用于最终帧级时间标注。
- **本地复核工作台与带帧号的提帧图**：已生成 `artifacts/ai-assistance/20261017/review.html`，支持视频导航、候选图片、AI建议、复核笔记保存与下载。播放器用于完整观看和粗定位；精确边界需对照原始帧号证据图。工作台不会自动签认标签。
- **Windows 照片应用**：查看 before/during/after 图片；必要时查看全图和裁剪图。
- **VS Code 或记事本**：填写 Markdown 规则和审核记录；结构化标签可用本地标注界面填写并导出 JSONL。不要手工拼接复杂原始 manifest。

### 人工结果放哪里

以下为原清单建议的输出位置。交付范围、规则、视频和事件文件现已存在；本轮新增的候选待审记录、签认模板及S1–S3隔离快照保存在 `artifacts/ai-assistance/20261017`。人工发布前须校验并统一工作版本，具体入口和待审状态见最新结果报告。

```text
C:\Users\27250\Documents\RFDETR-FallGuard\docs\manual_decisions.md
C:\Users\27250\Documents\RFDETR-FallGuard\data\annotations\gmdcsa24-recovery-v2\annotation_rules.md
C:\Users\27250\Documents\RFDETR-FallGuard\data\annotations\gmdcsa24-recovery-v2\video_reviews.jsonl
C:\Users\27250\Documents\RFDETR-FallGuard\data\annotations\gmdcsa24-recovery-v2\ground_truth_events.jsonl
C:\Users\27250\Documents\RFDETR-FallGuard\data\annotations\gmdcsa24-recovery-v2\candidate_reviews.jsonl
C:\Users\27250\Documents\RFDETR-FallGuard\data\annotations\gmdcsa24-recovery-v2\review_signoff.md
```

`data/` 已被 Git 忽略，人工标签需要另行备份。保留原始视频、原始候选清单和旧实验报告，不直接覆盖它们。

## 1. 人工确定交付范围与标注规则

**为什么需要人工：** 毕设验收要求、研究问题和模糊视频的标注约定需要你与指导老师确定，不能靠代码推断。

**工具：** VS Code/记事本；需要时与指导老师讨论。

**怎么做：**

1. 在 `docs\manual_decisions.md` 写明最终交付是“上传/录制视频分析原型”，还是必须包含“持续摄像头监控”。
2. 写明论文是否要报告事件召回、误报/小时、检测延迟，以及是否声称真实老人场景泛化。未计划验证的能力不要列为已完成目标。
3. 在 `annotation_rules.md` 固定以下约定，然后再大批量标注：
   - `fall`：视频可观察到的跌倒动作；受控数据集中的模拟跌倒也可按研究任务标为 fall，不能因为是演示就一律标成 not_fall。
   - `not_fall`：主动坐下、弯腰、正常躺下等非跌倒活动。
   - `uncertain`：遮挡、截断、画面不足，无法可靠区分；不要强行二选一。
   - **起点候选定义**：首次可观察到失衡并开始非正常下落的帧。
   - **终点候选定义**：本次下落过程结束、身体进入稳定支撑状态的第一帧；持续躺卧是否另记为状态区间需单独约定。
   - 重复动作如何分成多个事件、视频开始时已经倒地如何记录、画面切断如何处理。
   - 时间采用视频相对时间；帧号从 0 开始；事件区间采用 `[start, end)`。
4. 上述时间边界是建议起点，不是项目已有的最终人工标准。若老师要求不同定义，先改规则并写清版本，所有视频统一执行。

**做到什么程度算完成：** 上述问题都有明确答案；规则文件有版本、日期和确认人；没有“后面看测试结果再决定”的指标/标注约定。

## 2. 独立标注 Subjects 1–3 的完整视频真值

**为什么需要人工：** 候选由模型筛出来，只看候选会遗漏前端未发现的跌倒，无法可靠计算事件召回。

**输入位置：** 原始视频根目录下 Subject 1–3；按 manifest 的 `video_id` 和 `relative_path` 定位。共 123 段，而不是当前筛查的 12 段。

**工具：** 本地播放器 + 精确帧号标注界面/提帧图 + 人工记录文件。

**每个视频依次操作：**

1. 第一次观看不看模型判断、置信度和语义理由。路径中的 ADL/Fall 是数据集原标签，不能替代自己的观察；条件允许时可让 Codex 生成隐藏类别目录名的编号播放清单。
2. 完整播放一次，不仅观看模型提示的时间段。记录画面是否可读、是否多人、遮挡或截断。
3. 找到每一次真实跌倒动作；没有跌倒也必须留下“已完整观看，0 个事件”的记录。
4. 回到每次动作前后慢放/逐帧，按步骤 1 的定义确定起始帧与结束帧。
5. 为同一视频的真实事件依次编号，例如 `subject-1/fall/01#gt-1`。同一次跌倒即使被模型触发多次，也只建立一个真实事件。
6. 记录时间不确定性。只知道“约 2 秒”的情况不能填写成精确起点；保留待裁决或边界范围。
7. 保存视频审核记录与事件记录。最后一帧之后可作为半开区间结束边界，但不能伪造不存在的图像帧。

**建议记录字段（新的人工作业格式，后续由 Codex 转换）：**

| 文件 | 必填内容 |
| --- | --- |
| `video_reviews.jsonl`，每视频一条 | `video_id`、`subject_id`、`relative_path`、`reviewer`、`reviewed_at`、`watched_full_video`、`review_status`、`event_count`、`notes` |
| `ground_truth_events.jsonl`，每真实事件一条 | `ground_truth_event_id`、`video_id`、`person_local_id`、`start_frame`、`end_frame_exclusive`、`onset_observable`、`boundary_uncertain`、`reviewer`、`rule_version`、`notes` |

`person_local_id` 仅代表人类在当前视频中辨认的同一个人，不要填写为 ByteTrack 的预测 ID。视频无事件时不创建虚假的事件行，通过视频审核记录表达零事件。

秒数可由 Codex 计算和校验。当前 manifest 包含 fps，可用于现有管线口径下的 `frame_id / fps`；若用于精确延迟结论，还需由代码检查原视频时间戳与可变帧率情况，人工不必自行做算术。

**完成标准：**

- [ ] Subject 1：32/32 段完整观看并记录。
- [ ] Subject 2：48/48 段完整观看并记录。
- [ ] Subject 3：43/43 段完整观看并记录。
- [ ] 全部可判定事件有时间边界；无事件的视频也有明确记录。
- [ ] 遮挡、缺少起点和不确定事件单独列出，没有擅自填补时间。
- [ ] 首轮真值不依据模型预测修改。

## 3. 审核 Small 16 条与 Nano 14 条候选

**为什么需要人工：** 需要判断关键帧是否展示同一人、是否包含跌倒过程，以及多个候选是否指向同一真实事件。

**输入位置：** 第 0 节链接的两个 `semantic-candidate-manifest.json`。当前所有条目的 `human_review_status` 都是 `pending`。

Small 图片根目录：

```text
C:\Users\27250\Documents\RFDETR-FallGuard\artifacts\semantic\gmdcsa24-recovery-v2-eventwise
```

Nano 图片根目录：

```text
C:\Users\27250\Documents\RFDETR-FallGuard\artifacts\semantic\gmdcsa24-recovery-v2-eventwise-nano
```

例如候选 `subject-1/adl/01#event-1`，对应子目录：

```text
subject-1__adl__01\event-1\
  before-full.jpg
  before-person.jpg
  during-full.jpg
  during-person.jpg
  after-full.jpg
  after-person.jpg
```

以 manifest 实际记录为准；若没有 person crop，记录缺失，不要求每条必有六张图。

**每条候选依次操作：**

1. 记录模型分支 `small` 或 `nano` 和完整 `candidate_id`。两个分支可能出现同名候选，必须联合标识。
2. 先按 before → during → after 看三张人物图，独立判断这些输入是否足以支持 `fall / not_fall / uncertain`。
3. 再看对应全图，检查是否裁错人、裁掉关键身体部分、人物身份变化、空裁剪或关键动作不在这三帧中。
4. 对照步骤 2 已独立标好的完整视频真值，填写对应 `ground_truth_event_id`；确属非跌倒候选则没有对应真值 ID。
5. 区分“完整视频确实发生跌倒”和“三张输入图不足以判断”。前者不意味着三帧语义输入一定应判 fall。
6. 若多个候选属于同一次跌倒，全部关联同一个真值 ID，并标明重复；不要为凑事件数复制真值。
7. 写一句可观察的理由，例如“人物主动扶床坐下，未见失衡”或“during 裁剪已换人，不能据此判断原人物”。不要复制 Qwen 理由充当人工理由。

**保存到：** `data\annotations\gmdcsa24-recovery-v2\candidate_reviews.jsonl`。

建议字段：`model_variant`、`candidate_id`、`video_id`、`reviewer`、`reviewed_at`、`review_status`、`visual_decision`、`matched_ground_truth_event_id`、`same_person_across_frames`、`crop_quality`、`temporal_coverage`、`duplicate_candidate`、`reason`、`rule_version`。

可使用的人工约定：`review_status=reviewed/needs_adjudication`；`visual_decision=fall/not_fall/uncertain`；质量项可为 `good/bad/uncertain`。这些是独立标注文件的建议字段，**不是现有程序已实现的 schema**。

**完成标准：**

- [ ] Small 16/16 条有独立审核结果。
- [ ] Nano 14/14 条有独立审核结果。
- [ ] 模糊项写明原因并送裁决；不是把所有 pending 机械改成 reviewed。
- [ ] 错裁剪、时间覆盖不足、重复触发有明确标记。
- [ ] 后续全量三折新增候选按同样方式补审；这 30 条不是整个实验的最终标签量，也不是 30 个独立视频。

**重要接口限制：** 现有 `evaluate_local_qwen_zero_shot.py` 读取 `expected_semantic_decision_weak`；`summarize_semantic_cascade.py` 仍汇总弱视频标签。新增 `evaluate_reviewed_events.py` 可在规则、标签和签认校验通过后读取人工事件，要求完整预测区间和人工人物映射；旧候选manifest不能直接作为它的预测输入。只改审核状态或 `formal_ground_truth` 不会完成评估接入。

## 4. 人工裁决争议并签认标签版本

**工具：** 同一视频/关键帧查看工具；`review_signoff.md`。

**怎么做：**

1. 让 Codex 汇总所有 `uncertain`、边界不清、关联冲突及质量异常项。
2. 由另一位审核者或指导老师复看争议项；资源允许时，再独立复核明确的正例、负例及边界案例。第二人复核是提高可信度的建议，不应伪称项目已有硬性要求。
3. 对每个分歧记录双方意见、最终裁决和理由。确实无法判断时保持不确定，并明确它能用于哪些指标、哪些指标排除；保留排除数量。
4. 在 `review_signoff.md` 写明规则版本、审核人、审核范围、争议数量、解决数量、保留不确定项及适用指标。
5. 固定一个标签版本。后续如果发现标错，新增修订记录，不静默覆盖已报告实验使用的标签。

**完成标准：** 全部待处理项都有处置；“已审核但证据不足”与“完全没审核”能够区分；任何正式指标都能追溯到标签版本和纳入范围。

## 5. Subject 4：何时人工看、怎样完成

**2026-11-29 更新：** 用户确认曾依据 S4 画面或草稿调参。下方“锁定测试”的步骤是历史计划，**不再适用于独立测试声明**；S4 只能用于已披露的开发／诊断复核。新的独立测试须另选未参与调参的数据，见[独立性审计](../artifacts/s4-readiness-20261129/s4-independence-audit.json)和[候选来源](../artifacts/s4-readiness-20261129/独立测试候选.md)。

**2026-11-30 更新：** 用户确认此前未接触 CAUCAFall 或 FallVision；项目旧视频的跌倒帧选择属于开发标注。当前完整级联已冻结并在 CAUCAFall v4 的 100 段原始视频上完成一次性外部视频级测试，100 段全部有效，TP 50、FP 15、FN 0、TN 35、F1 86.96%、特异度 70%。[结果和 15 段误报清单](../artifacts/external-test-caucafall-v4-20261130/结果说明与误报清单.md)已生成。下面的 S4 操作步骤只供历史计划参考，S4 复核仍可作为诊断工作。

**历史计划中的边界：** 原恢复协议将 Subject 4 保留为锁定测试，共 37 段；这一独立性前提已失效。

**文件位置：** 同一原始视频根目录下 `Subject 4`；具体 37 条以 manifest 为准。

**两种处理方式：**

1. 如果只有你一位标注者：先完成 S1–S3，待模型、阈值、规则和实现冻结后，再完整审核 S4；按与前面一致的规则标注，仍应先于查看模型预测。
2. 如果有独立审核者：可由其盲标 S4，并在方案冻结前对调参人员封存视频观察结论和标签。

S4 的人工结果另存为 `data\annotations\gmdcsa24-locked-s4\` 下对应的规则、视频审核、事件标签和签认文件，不混入 S1–S3 训练或选择数据。

**完成标准：** 37/37 段处理完毕；规则与开发阶段一致；有审核和解封记录；没有因查看 S4 而更改当前方案再将其称为独立测试。锁定模型运行、指标计算和报告生成交由程序完成，不属于你必须手工操作的工作。

## 6. 条件事项：真实场景与持续监控人工验收

如果步骤 1 确定只交付有限视频原型，本项不是当前必做阻塞。

**需要人工的部分：**

1. 与老师/使用方确定场景、相机位置、遮挡、光线和允许记录的范围。
2. 如果采集真人数据，落实参与者同意及数据使用范围；不要为了补数据安排老人或无保护人员真实跌倒，可使用已有许可数据或受控、安全的模拟场景。
3. 现场摆放设备、观察画面是否覆盖目标区域，并独立记录真实动作和告警是否出现。
4. 在开发完成持续监控功能后，按事先确定的时长和场景做人工验收，记录漏报、误报、断流恢复与告警可见性。

**工具：** 实际相机/测试电脑、原型界面、本地记录文件。

**建议输出：** `docs\manual_decisions.md` 记录验收标准；独立新采集材料与场景记录存到 `data\external_validation\`；人工验收结论存到 `docs\manual_acceptance.md`。这些路径尚未创建。

**完成标准：** 事先确定的场景逐项有通过/失败记录及证据；失败不能直接标为完成。是否满足“真实老人泛化”需要相应独立数据支持，普通模拟演示不能代替。

## 7. 条件事项：项目许可证选择

**现有说明：** [BLOCKERS.md](C:/Users/27250/Documents/RFDETR-FallGuard/BLOCKERS.md) 将许可证列为待用户选择事项。

**怎么做：** 与拥有代码授权决定权的人确认是否允许公开、采用什么许可证；在 `docs\manual_decisions.md` 写下明确名称与决定人。需要了解具体法律条款时再单独查证，不凭本清单作授权判断。

**完成标准：** 明确选择或明确暂不授权。标准 `LICENSE` 文件的生成和仓库整理可由 Codex 完成。它不阻塞本地人工标注与实验。

## 哪些不用你手工完成

- 生成 123 段视频的待审清单、编号播放列表、逐帧图片和标签模板。
- 路径定位、哈希、帧号/秒数转换、字段校验、重复检查和备份清单。
- 把独立人工标签转换为现有 `GroundTruthEvent` 等程序格式，补接评估入口。
- 全视频三折运行、阈值选择、配置冻结、锁定测试门禁、消融、性能统计和置信区间。
- 修代码、整理临时文件、运行质量检查、同步状态文档。
- QLoRA 训练当前仍暂缓，不需要你现在手工准备训练环境或启动训练。

## 人工完成后如何交接

你可以直接告诉 Codex：“人工标注放在 `data\annotations\gmdcsa24-recovery-v2`，规则版本为 X，已审核哪些 subject，哪些争议尚未解决，请先校验并接入评估。”

最小交接包为：`annotation_rules.md`、`video_reviews.jsonl`、`ground_truth_events.jsonl`、`candidate_reviews.jsonl`、`review_signoff.md`。这些文件可以由工具自动生成结构，你只需填入观察与裁决。交接时不用手工修改模型报告中的分数。
