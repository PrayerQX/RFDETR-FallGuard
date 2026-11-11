# 2026-11-12 工程验证与版本快照

本轮于 11 月 11 日开始，11 月 12 日完成。工程检查通过；正式科研验收仍需人工标注发布、
预先声明的分组实验和独立性审计。本地证据目录为 `artifacts/engineering-20261111/`，
历史检查失败记录保留在 `artifacts/completion-audit-20261111/`。

## 修复范围

- 修复两份脚本的格式及长行，保留人工笔记和来源说明字符串的原值。
- 补全 JSON 报告、计数器、图片引用和候选集合的类型；人物轨迹键明确为
  `(source_id, session_id, track_id)`，避免与来源哈希检查中的字符串变量混用。
- 四／五图确认逐个检查可空图片引用后组成请求，保留原图像顺序和告警判断；删除失效的
  `type: ignore`，未降低 mypy 严格程度或扩大检查排除范围。
- 上下文构图脚本分开保存完整图引用与原始帧，避免在同一字典混放布尔标记和图片记录。
- 真实 UI 验证报告记录执行指纹、页面源码哈希及配置哈希，并在结束时检查其保持不变。
- 更新 `IMPLEMENTATION_STATUS.md`、`BLOCKERS.md` 和 README，保留历史结果的日期与限制。

未修改人工标注、阈值、提示词或告警规则；未调用付费服务；未打开 S4 视频。

## 验证结果

| 检查 | 结果 | 本地证据（相对于证据目录） |
|---|---|---|
| Ruff format | 190 个文件通过 | `project-readiness.json` |
| Ruff lint | 通过，0 项问题 | 同上 |
| 严格 mypy | 124 个源码文件通过，0 项报错 | 同上 |
| 默认 pytest | 232 通过，2 项付费测试未选择，1 条已知 ByteTrack 弃用警告 | 同上 |
| compileall | 通过 | 同上 |
| 当前实现的完整缓存回放 | 123 段、25,544 帧、176 个原始事件、89 个动作复核候选 | `replay-all/motion-candidates.json` |
| 真实模型 HTTP 跌倒样例 | S2/fall/08，181 帧，告警，7 张画廊图片，报告下载 HTTP 200 | `ui-http-fall/report.json` |
| 真实模型 HTTP 非跌倒样例 | S2/adl/22，182 帧，不告警，15 张画廊图片，报告下载 HTTP 200 | `ui-http-nonfall/report.json` |
| 实验脚本及两种构图模式 | S2/fall/08，动作候选提取、完整图和扩大裁剪均通过 | `motion-experiment/`、`context-experiment-full/`、`context-experiment-expanded/` |
| 冻结校验 | 源码、标注保持不变；归档逐文件哈希与工作区一致 | `verification.json` |

完整回放复用已有检测结果，重新解码原视频并执行当前跟踪、事件和关键帧逻辑；它不重新运行
检测器或 Qwen。两个 HTTP 用例实际运行 Small、ByteTrack 和本地 Qwen，检查源视频身份、
帧数、告警结果、图片 URL 和下载 JSON。它们是集成回归用例，不是准确率估计。

构图脚本的 `expanded` 模式需要每张图包含 `bbox_xyxy`，应使用
`experiment_motion_rechecks.py` 的候选输出。本轮曾向该模式传入无此字段的集成回放候选，
得到 `KeyError`；该失败产物保留在 `context-expanded/`，随后使用正确生产端重新验证成功。
`full` 模式支持两种输入。没有为了通过检查伪造人物框或覆盖失败记录。

10 月 28 日的 123 段全真实模型实跑（F1 94.4%）仍只属于当时留档版本的开发集实验。
本轮未重新进行 123 段完整模型推理，也未把历史指标重新标记为当前版本成绩。

## 固定版本与复核

`validation-start.json` 记录验证开始时的源码及配置哈希、执行指纹、标注文件哈希和 Git 基线。
`freeze-manifest.json` 记录最终源码归档的逐文件 SHA-256、归档哈希及证据文件哈希；
`engineering-source.zip` 包含修复后的代码、配置、测试和文档，包括现有未提交及未跟踪文件。
数据集、权重、密钥和虚拟环境不放入源码归档。`runtime-assets.json` 单独记录检测检查点、
Qwen 模型文件和数据清单哈希；两个 `environment-*.txt` 保存实际包版本。

该归档是工程快照，没有创建 Git 提交或科研标注发布。后续继续修改工作区不会改变这份归档。
如要检查工作区是否仍与它一致，在项目根目录执行：

```powershell
.\.venv\Scripts\python.exe artifacts/engineering-20261111/verify_freeze.py
```

复核器会检查源码归档与工作区、证据文件及人工标注哈希，并将当前结果打印到终端；
它不会覆盖已经保存的验证记录。传入 `--assets` 还会重新读取模型文件并检查其哈希。

## 复现主要检查

以下输出目录必须不存在或为空，避免覆盖本轮证据。请在项目根目录执行：

```powershell
.\.venv\Scripts\python.exe scripts/check_project.py --run-quality --output-json artifacts/engineering-recheck/project-readiness.json
.\.venv-1080ti\Scripts\python.exe scripts/replay_integrated_motion.py --all-development --output artifacts/engineering-recheck/replay-all
.\.venv-1080ti\Scripts\python.exe scripts/acceptance_real_ui_http.py --video-id subject-2/fall/08 --output artifacts/engineering-recheck/ui-http-fall
.\.venv-1080ti\Scripts\python.exe scripts/acceptance_real_ui_http.py --video-id subject-2/adl/22 --output artifacts/engineering-recheck/ui-http-nonfall
```

GPU 用例依次运行，使用兼容 GTX 1080 Ti 的 `.venv-1080ti`。默认质量检查仍使用 `.venv`。
人工事件边界、主标注与快照差异、签署发布、正式事件级指标与告警延迟，以及 S4 独立性审计
仍见 `BLOCKERS.md`；这些没有因工程检查通过而自动完成。
