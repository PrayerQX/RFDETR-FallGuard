# 已签 76 段上的 Small / Nano 完整级联对照

2026-11-30，运行 Nano 前固定。沿用 `artifacts/s4-readiness-20261129/effective-config-candidate.json` 中已冻结的 Small＋ByteTrack＋运动重检＋Qwen3.5-4B 配置、同一代码及 1080 Ti 环境。Nano 组只把 `detector.model_variant` 从 `small` 改为 `nano`，并把 `detector.weights_path` 改为 `checkpoints/nano/checkpoint_best_total.pth`；检测置信度、跟踪、时序、语义提示、告警规则不另行调参。Small 组读取已冻结的完整 123 段原始运行，只取同一已签 76 段。Nano 组运行这 76 段全视频，技术失败不得默认为阴性。

主指标为视频级 TP、FP、FN、TN、精确率、召回率、F1、特异度、覆盖率；每段有任一 `should_alert=true` 即判跌倒。真值沿用签认发布版本中的 15 段阳性、61 段阴性。记录逐段耗时和 GPU 峰值，说明 Small 与 Nano 来自不同批次运行。按 Subject 1、2、3 分别列出同一指标并记录样本数；这些是**开发集主体分层诊断**。

现有 Small 配置曾依据 S1–S3 调整，历史 Nano 方案也曾在部分主体上筛查；因此把当前配置按主体重算不能追溯成为未参与选型的留一主体独立验证。正式主体隔离验证须在每折只用其余主体选模型和阈值，持出主体全视频仅用于该折一次评估，并记录每折配置、运行指纹和标签范围。S4 也曾被用于调参，不能补作独立主体测试。CAUCAFall 首次外部测试结果维持原冻结记录。
