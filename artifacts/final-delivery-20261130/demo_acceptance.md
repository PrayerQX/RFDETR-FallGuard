# 冻结版本演示验收单

状态：**自动接口验收已通过；浏览器视觉与演示操作待人工签收。** 演示配置为 [1080ti-current-frozen.yaml](../../configs/runtime/1080ti-current-frozen.yaml)，从当前冻结有效配置生成，经 `AppConfig` 逐字段回读一致。当前本地服务已在 [http://127.0.0.1:7860/](http://127.0.0.1:7860/) 启动并返回 HTTP 200；服务重启命令见文末。

| 用例 | 自动结果 | 可核对证据 |
| --- | --- | --- |
| 跌倒：S1/Fall/03 | 176 帧，至少一次告警，9 张画廊图，下载 JSON HTTP 200，源视频 SHA-256 一致 | [真实 HTTP 报告](ui-http-fall/report.json) |
| 非跌倒：S1/ADL/01 | 245 帧，无告警，6 张画廊图，下载 JSON HTTP 200，源视频 SHA-256 一致 | [真实 HTTP 报告](ui-http-nonfall/report.json) |
| 空输入 | 返回 `Upload a video for real mode.` 提示 | [接口记录](ui-http-empty.json) |

这两项是真实 Small＋ByteTrack＋本地 Qwen 的接口测试，不是模拟模式。两个用例均核对了运行前后的 UI 源码与配置哈希，自动状态为 `passed`。它们证明当前机器上的上传处理接口、告警结果、图片服务与下载链路可用；**最终浏览器页面的观看体验仍需人验收**。

## 人工签收步骤

1. 打开 [本地演示页](http://127.0.0.1:7860/)，进入 **Pipeline Demo**。选择 `Real offline video`、`small`、`local_qwen`，权重框留空。
2. 上传 [跌倒视频 S1/Fall/03](<../../data/raw/gmdcsa24/extracted/ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d/Subject 1/Fall/03.mp4>)。点击运行，确认结果显示 176 帧、有 `should_alert=true`，关键帧图能打开且人物与视频对应；下载 JSON 并确认同一源视频与事件。
3. 上传 [非跌倒视频 S1/ADL/01](<../../data/raw/gmdcsa24/extracted/ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d/Subject 1/ADL/01.mp4>)。确认结果显示 245 帧、无 `should_alert=true`，图片与下载仍可用。非跌倒视频也可能出现供复核的候选事件图片，验收判据是**最终告警**。
4. 不上传视频时点击真实运行，确认出现缺视频提示且不保留上一段的事件；接口提示已自动验证，页面状态仍待人工签收。
5. 记录演示日期、浏览器、两段视频的观看结论、结果下载是否可打开、截图或录屏位置，并由演示者签名。若需要摄像头录制输入，也应现场测试录制、处理和下载；当前自动记录只覆盖本地视频上传。

| 待填项 | 人工记录 |
| --- | --- |
| 演示者／日期 | 待填写 |
| 浏览器及页面是否正常 | 待填写 |
| 跌倒片段画面、告警和下载 | 待填写 |
| 非跌倒片段画面、无告警和下载 | 待填写 |
| 空输入与重复运行状态 | 待填写 |
| 截图或录屏路径 | 待填写 |
| 最终验收结论 | 待填写 |

若本地服务已停止，在项目根目录运行：

```powershell
.\.venv-1080ti\Scripts\python.exe app\gradio_app.py --config configs\runtime\1080ti-current-frozen.yaml --host 127.0.0.1 --port 7860
```

演示定位为**上传或录制完成片段的离线分析**。目前的独立外部测试吞吐约 3.87 帧／秒，不能把这个页面演示写作实时连续监控验收。
