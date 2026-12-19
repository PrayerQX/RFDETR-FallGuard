# 2026-11-30 实验、论文与演示交付包

**状态：自动整理和当前配置接口验收已完成；论文内容与浏览器演示待人工核验。** 本包集中列出当前可追溯的结果。旧版实验报告保留原日期和口径，不覆盖已签标签、冻结外部首测或原始运行。

## 可直接使用的材料

| 文件 | 用途与范围 |
| --- | --- |
| [视频级统一实验表](tables/video_results.csv) | 4 组开发对照、固定候选 Qwen 门控、Small/Nano 与 CAUCAFall 外部首测；每行保留数据范围和证据编号 |
| [事件级正式开发集表](tables/event_results.csv) | 已签 76 段中 15 个真值事件的一对一时间区间评分；与视频级表分开 |
| [运行开销表](tables/performance.csv) | 帧数、耗时、FPS、显存和每项计时口径 |
| [失败案例清单](tables/failure_cases.csv) | Small 4 段、Nano 4 段开发集视频级误报及外部 15 段已人工确认误报；部分视频跨组重复列出 |
| [四组对照图 PDF](figures/four-stage-video-comparison.pdf) · [PNG](figures/four-stage-video-comparison.png) | 仅展示同一已签 76 段的 F1 和误报数；[图表来源与替代文字](figures/figure-manifest.json) |
| [论文方法、结果与局限草稿](paper_methods_results_draft.md) | 每个事实段落标注主张和证据 ID，供作者核验后改入学校模板 |
| [证据清单](evidence_manifest.json) · [主张登记](claims.csv) | 21 份本地来源的 SHA-256 与 19 条草稿主张；人工核验状态仍为 `pending` |
| [冻结演示验收单](demo_acceptance.md) | 两段真实模型 HTTP 用例和空输入已通过；列出浏览器人工签收步骤 |

## 本包的核心数值

- 已签 S1–S3 开发集：76 段纳入，15 段跌倒、61 段非跌倒；完整级联**视频级** TP 15、FP 4、FN 0、TN 57，F1 88.24%。独立的**事件级** TP 14、FP 5、FN 1，F1 82.35%。两种统计单位不能互换。
- 四组视频级 F1：仅检测 55.56%、检测加跟踪 57.69%、时序 41.10%、完整级联 88.24%。Qwen 固定 90 条完整三视图候选的门控消融：关闭 45.45%、开启 93.75%；后者不是完整系统 F1。
- Small/Nano 在同一 76 段上视频级 F1 均为 88.24%，但两段非跌倒视频的误报归属不同。按主体拆表只属于开发诊断；真正未见主体的留一主体验证尚未完成。
- 预登记 CAUCAFall v4 首次外部视频级测试：100/100 技术成功，TP 50、FP 15、FN 0、TN 35，F1 86.96%、特异度 70.00%；15 段误报均已有人工复核结论。其处理速度约 3.87 帧／秒，不能宣称持续实时监控。

## 已自动验收

- 冻结演示 YAML 与当前有效配置经 `AppConfig` 回读逐字段相同。
- 真实模型 HTTP 跌倒、非跌倒用例均 `passed`：源视频哈希、帧数、最终告警、图片访问和结果 JSON 下载一致；空输入返回提示。
- 表格生成器逐项核对已签发布、事件评分、四组对照、Qwen 门控、Small/Nano、外部首测和人工误报笔记；对不完整或不一致输入会中止。
- 图表源 CSV 与导出 PDF/PNG 的哈希已记录；静态检查和生成命令通过。

## 需要人工完成

1. 按 [演示验收单](demo_acceptance.md) 在 [当前本地演示页](http://127.0.0.1:7860/) 观看两段视频、检查画廊和下载结果，填写演示者、日期、截图或录屏及最终结论。接口自动通过不等于视觉签收。
2. 作者逐条核对 [论文草稿](paper_methods_results_draft.md)的 19 条主张与证据，补入学校模板、真实文献引用、数据使用与伦理要求、AI 使用披露和作者批准。证据清单中的 `human_verification` 尚未更新为完成。
3. 如答辩要求未见主体泛化或实时连续监控，需另外取得对应数据并验收；现有 S1–S3/S4 和离线吞吐不能补写成已完成。

## 复现

在项目根目录使用本地 1080 Ti 环境运行：

```powershell
.\.venv-1080ti\Scripts\python.exe scripts\build_final_delivery_20261130.py
.\.venv-1080ti\Scripts\python.exe app\gradio_app.py --config configs\runtime\1080ti-current-frozen.yaml --host 127.0.0.1 --port 7860
```

论文图 PDF/PNG 已保存。如需重画，请先保留本轮图件，再在全新输出目录运行 [绘图脚本](../../scripts/plot_final_experiments_20261130.py)；脚本会拒绝覆盖现有图件。当前尚未提供学校或期刊图件尺寸要求，图为可审核初稿。
