# GTX 1080 Ti：Small 短训练、验证与检查点回读

完成日期：2026-10-18，北京时间。

**已通过：Small 的前向、反向、优化器更新、每轮验证、检查点保存、重新加载、重新验证及推理。** 使用独立 `.venv-1080ti`，原有生产检查点未替换。结合此前的 CUDA、视频检测和 Qwen 三图实测，现在已有证据支持在这张卡上继续开展 Small 训练实验。

本次是小样本工程测试，不是正式训练或泛化性能评估。训练损失下降，但验证损失小幅上升；不能据此宣布模型已收敛或精度提升。

## 测试配置与数据

| 项目 | 实际值 |
| --- | --- |
| GPU / CUDA / PyTorch | GTX 1080 Ti 11 GiB / CUDA runtime 12.6 / `2.11.0+cu126` |
| 训练框架 | RF-DETR 1.9.1 官方 Lightning 模块与 trainer；PyTorch Lightning 2.6.6 |
| 模型 | Small，512×512，FP32，单 GPU；全模型微调，没有冻结骨干 |
| 训练设置 | 2 epochs，batch size 1，梯度累积 4，学习率与 encoder 学习率均为 1e-5 |
| 其他设置 | seed 1080，num_workers 0，关闭 EMA、多尺度、scale jitter、编译与云日志；梯度裁剪 0.1 |
| 训练子集 | 32 张图、38 个框：fallen 10、lying 8、sitting 8、standing 12 |
| 验证子集 | 16 张图、17 个框：fallen 4、lying 4、sitting 4、standing 5 |
| 初始权重 | 原 `checkpoints/small/checkpoint_best_total.pth`，作为微调起点，不恢复旧优化器 |

数据来自现有 `data/processed/fallen-person/dataset` 的 train / valid 分区，分别抽取覆盖四类的子集，未读取测试分区或 GMDCSA24 S4。子集复制到本次产物目录；检查图片解码、尺寸、标注边界、类别映射、文件哈希，并排除选中图片之间的完全重复。近重复、人物/视频组隔离及初始权重对验证图像的历史暴露未建立保证，因此这些验证指标仅用于检查运行链路。

完整参数见 [模型配置](../artifacts/training-1080ti-20261018/model-config.json)、[训练配置](../artifacts/training-1080ti-20261018/train-config.json)，数据来源及逐图哈希见 [子集审计](../artifacts/training-1080ti-20261018/subset-audit.json)。

## 损失与权重更新

| 指标 | 第 1 轮 | 第 2 轮 |
| --- | ---: | ---: |
| 训练批次数 | 32 | 32 |
| 平均训练总损失 | 3.635752 | 3.330315 |
| 验证总损失 | 4.046922 | 4.084803 |
| 子集 mAP@50:95，仅作运行记录 | 0.802672 | 0.778678 |

共 64 个训练批次、16 次优化器更新。64 个训练损失均有限，范围 1.674948–8.078955，没有 NaN / Inf。16 次更新前检查的梯度范数均有限且非零，裁剪前范围约 10.31–1071.69，采用框架梯度裁剪阈值 0.1。分类头权重最大绝对变化为 `0.0001292825`，确认实际发生了权重更新。

“损失正常”指能完成有限损失计算、反向传播和有效更新，没有数值错误或显存溢出。两轮的平均训练损失下降约 8.4%；验证损失增加约 0.94%，mAP 也略降。这不足以证明收敛或泛化改善，更不能把此处 mAP 写成项目正式实验成绩。验证损失与训练损失的计算路径也不同，不应直接比较二者的绝对大小。

## 耗时与显存

| 项目 | 实测 |
| --- | ---: |
| 训练与两轮验证、自动检查点写出合计 | 18.114 秒 |
| 64 个训练批次计时合计，含监测开销 | 12.808 秒 |
| 第 1 / 第 2 轮验证 | 0.967 / 0.924 秒 |
| 显式保存完整最终检查点 | 1.054 秒 |
| 重新加载完整检查点 | 0.504 秒 |
| 重新加载后再跑 16 图验证 | 1.408 秒 |
| 加载最佳推理检查点并推理一张图 | 0.461 秒 |
| 训练期间 PyTorch 分配显存峰值 | 1344.47 MiB，约 1.31 GiB |
| 训练期间 PyTorch 保留显存峰值 | 1472 MiB，约 1.44 GiB |
| 训练期间整卡采样显存峰值 | 2073 MiB，约 2.02 GiB |

整卡显存约每秒采样一次，包含桌面与驱动，可能漏掉短时峰值；PyTorch 峰值来自 allocator。此次内存余量较大，但这是关闭 EMA、固定分辨率、batch 1 的配置，不能将显存数字直接套用于更大 batch、更多目标、不同分辨率或与 Qwen 同时驻留。计时含同步与检查开销，不属于正式吞吐基准。

## 保存与重新加载检查

1. 两轮自动产生 `checkpoint_0.ckpt`、`checkpoint_1.ckpt`，以及最佳推理权重 `.pth`。
2. 显式保存 [smoke-final.ckpt](../artifacts/training-1080ti-20261018/training/smoke-final.ckpt)，包含 `global_step=16` 和非空优化器状态。
3. 在后续独立进程中读取该文件；对照第二轮自动检查点，检查键集合及 **488 个状态张量逐一完全一致**。
4. 重新验证得到损失 **4.084803104400635**，与保存前最后一轮验证完全一致。
5. 通过 `RFDETRSmall.from_checkpoint()` 加载 [checkpoint_best_total.pth](../artifacts/training-1080ti-20261018/training/checkpoint_best_total.pth)，成功推理一张验证图，得到 1 个检测框；框坐标和置信度均为有限值。

最佳推理权重按验证 mAP 选择，此次来自第 1 轮；完整最终检查点来自第 2 轮，二者用途不同。这里只验证完整检查点包含优化器状态，没有进一步执行中断后恢复训练的优化器更新。

全部检查点路径、大小和 SHA-256 已写入 [结构化报告](../artifacts/training-1080ti-20261018/report.json)，推理结果见 [回读检测输出](../artifacts/training-1080ti-20261018/reloaded-detections.json)。这些短测权重应保留为测试产物，不自动替换项目原模型。

## 调整与日志保留

最初两次在训练启动前，验证脚本分别遇到审计函数返回值顺序和模型配置字段名适配问题，已修正，原日志存于 `attempt-1-audit/`、`attempt-2-config/`。

两轮训练和保存成功后，首次回读使用 `strict=True` 与 RF-DETR 模块固有的 `strict_loading=False` 冲突。修正为官方允许的加载方式，并增加完整键集合与逐张量相等检查。随后直接使用已保存检查点完成验证，未重复训练。训练日志及该次错误保存在 [attempt-3-trained/run.log](../artifacts/training-1080ti-20261018/attempt-3-trained/run.log)，成功回读日志在 [run.log](../artifacts/training-1080ti-20261018/run.log)。

因此报告中 `fit_seconds_including_validation_and_checkpoints` 是训练耗时，`total_wall_seconds` 是最终回读验证进程耗时；训练进程总耗时另存于 `prior_attempt_wall_seconds`。训练显存采样位于 `attempt-3-trained/gpu-samples.json`，最终回读采样位于 `gpu-samples.json`。

初始检查点仍有缺少 `args.num_queries / args.group_detr` 的历史元数据提示；本次采用库的兼容加载。默认增强使用 torchvision，库提示其像素处理与旧 Albumentations 默认行为不同。这些提示不阻止本次运行，但正式对照实验必须固定架构、初始化来源和增强配置，不能直接混用历史成绩。

## 环境与复现

只在 `.venv-1080ti` 内补装 `rfdetr[train]`，安装时保留 CUDA 12.6 约束。当前 83 个包通过依赖检查；本次版本锁见 [1080ti-training-lock.txt](../configs/runtime/1080ti-training-lock.txt)。先前 `1080ti-lock.txt` 仍保留最初推理测试的版本快照，重建含训练功能的环境请使用新的训练版本锁。

原 `.venv` 配置和核心包版本未变；原 Small 检查点及源 train / valid 标注 JSON 的哈希未变。

从项目根目录复现完整流程，使用新的输出目录：

```powershell
.\.venv-1080ti\Scripts\python.exe -u scripts\validate_1080ti_training.py --output artifacts/training-1080ti-recheck
```

若仅需复核本次已经保存的检查点，现有报告已包含完整证据；脚本中的 `--verify-report` 用于从归档的训练报告继续失败后的回读验证，不会重新训练。

接下来可以用本配置开展更长的训练与验证，按实际任务逐步扩大数据范围。正式交叉验证、消融、Qwen 微调、全程稳定性和两模型并发仍需分别验证；人工标签审核与实验协议冻结仍是项目完成条件。
