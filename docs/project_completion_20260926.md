# 项目完成度盘点（2026-09-26）

## 总体判断

工程原型主体已完成，真实检测器与本地语义模型已有运行证据；完整实验闭环和持续实时监控尚未完成。不能把小样本筛查的满分作为最终准确率。此次检查基于当前工作区、保存的实验报告和重新执行的默认测试，没有重新运行 GPU 实验、付费 API 或锁定测试。

## 已完成与证据边界

| 模块 | 当前状态 | 证据及限制 |
| --- | --- | --- |
| 工程基础 | 已完成 | 配置、数据结构、日志、视频、计时、会话隔离与 mock 端到端流程已实现 |
| RF-DETR Nano / Small | 已训练并验证 | 保存了官方权重推理、四类姿态两轮微调及评估记录；工程测试 mAP50:95 分别为 0.6940 / 0.7071，训练数据存在跨划分近重复，不能据此声称泛化能力 |
| ByteTrack、时序、事件、关键帧 | 已实现并测试 | 包含高召回前端改动；当前改动部分尚未提交；旧规范中静态 lying 不启动候选的描述需与新配置区分 |
| 本地 Qwen3.5-4B | 小样本真实验证完成 | Small 16 个、Nano 14 个候选事件已有语义结果；每个模型仅覆盖相同的 12 段筛查视频 |
| 语义级联 | 筛查完成，正式实验未完成 | 两个模型均得到 TP=6、FP=0、FN=0、TN=6；报告明确为弱视频标签，非人工事件真值 |
| 云端语义 | 文本工程连通测试已有历史记录 | provider_evaluation_20260812.md 记录合成文本矩阵；不代表真实图像事件准确率，也未在此次重新调用 |
| 告警与 Gradio | 原型已实现 | 告警决策、日志、上传视频与摄像头录制片段；尚非持续摄像头监控服务 |
| 评估与实验追溯 | 基础设施已实现 | 检测、事件、性能记录和阈值冻结工具已存在；完整最终实验产物仍待补齐 |
| QLoRA | 基础设施存在，训练暂缓 | 先完成人工标注与零样本验证，只有发现稳定语义错误且训练条件满足时再考虑 |

历史 Fall29 锁定测试：374 段，TP=139、FP=19、FN=64、TN=152；precision=0.8797、recall=0.6847、F1=0.7701。该测试已经打开，后续仅用于诊断，不得重新用于选阈值。64 条漏检中的 50 条已进入时序候选但未确认，14 条未进入 suspected；因此时序确认和级联验证是关键改进方向。

## 必须继续完成的工作（按顺序）

1. **人工事件标注。** 当前 Small 的 16 条和 Nano 的 14 条候选全部为 `human_review_status=pending`。先审核已有候选并固定标注规范；全量运行后继续补齐新增候选。两模型候选可来自相同视频，不应视为 30 个独立样本。若要报告事件召回和检测延迟，还需独立审核源视频、标出真实跌倒事件与起始时间，不能仅审核模型找到的候选。
2. **完成 Subjects 1–3 全视频三折验证。** 已有三折 manifest 和恢复协议；现有报告仅证明 fold-s3 的小样本筛查。按预声明协议比较 Nano / Small、基线 / 高召回前端和语义复核效果，汇总各折事件指标与失败案例。
3. **冻结生产方案。** 仅使用恢复交叉验证结果选模型、阈值和语义配置；保存匹配的配置、权重、数据及实现指纹，生成适用于恢复协议的锁定测试确认产物并验证解锁门禁。
4. **一次性完成 Subject 4 锁定测试。** 当前已保存报告声明未评估 Subject 4。冻结后全量执行，汇总分阶段计数、置信区间、语义 schema 成功率、失败案例；不能根据结果反向调参。
5. **补齐消融和性能评估。** 汇总 detector_only、detector_tracking、temporal、full 对照；测量当前机器上的端到端 FPS、延迟 p50/p95 和内存/显存。保存记录中本地语义平均耗时约 13 秒/事件，必须验证其对实际告警路径的影响。误报/小时需有效监控时长，检测延迟需人工起始时间。
6. **整理交付与论文证据。** 更新 README、IMPLEMENTATION_STATUS、BLOCKERS 及规范中的过期描述；整理待提交源码、测试、CI 和临时产物，形成最终可复现命令、实验表格和演示材料。

## 取决于交付范围的工作

- 如果要求实时监控：补持续摄像头/视频流读取、断流恢复、异步语义队列、背压、连续运行验证及告警交付。
- 如果声称真实老人场景泛化：需要独立、未用于调参的真实场景数据与人工标签。
- QLoRA 不是目前必须补做的步骤；先验证零样本方案是否存在值得训练解决的重复错误。
- 项目许可仍待选择；ByteTrack 固定版本的弃用警告需要后续迁移安排。

## 本次质量检查

- `.venv/Scripts/python.exe -m pytest -q`：108 passed，2 deselected；付费 API 测试默认未运行。警告为 ByteTrack 弃用和 pytest 缓存写入权限。
- `.venv/Scripts/python.exe -m mypy src app scripts`：77 个源文件通过。
- `.venv/Scripts/python.exe -m ruff check src app scripts tests datasets`：通过。
- `.venv/Scripts/python.exe -m ruff check .`：失败，135 条问题，涉及 `.tmp` 临时脚本；全仓库检查不能标为通过。
- 工作区包含未提交修改和未跟踪脚本、配置、CI、文档与 outputs，未代为提交或删除。

## 主要依据

- `docs/experiment_status_20260812.md`
- `docs/provider_evaluation_20260812.md`
- `configs/validation/gmdcsa24_recovery_cv_v2.yaml`
- `artifacts/semantic/gmdcsa24-recovery-v2-eventwise/small-cascade-summary.json`
- `artifacts/semantic/gmdcsa24-recovery-v2-eventwise-nano/nano-cascade-summary.json`
- 两个 eventwise 目录中的 `semantic-candidate-manifest.json`
- `README.md`、`IMPLEMENTATION_STATUS.md`、`BLOCKERS.md`、当前源码与测试
