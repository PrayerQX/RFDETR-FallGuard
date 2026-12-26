# 生成双房间监测演示的离线回放

脚本从两段已授权的开发视频、跟踪日志、模型运行报告和独立复算结果生成浏览器回放素材。两个画面分别来自受试者 1 的跌倒 01 和日常活动 01。它们来自独立录制，双窗并排只用于演示界面。不要据此推断同时接入摄像机的数量、实时推理速度或通知送达率。

原视频、输出视频、封面、跟踪数据和报告均保存在私有目录，不提交到 Git。遮蔽人体后仍可见房间和动作，不能以画面处理替代素材授权。

## 构建与校验

使用 Python 3.10 以上版本和支持 libx264 的 FFmpeg、FFprobe。测试版本为 FFmpeg 9.0.2。脚本仅使用 Python 标准库。下面的路径示例从脚本所在目录运行，实际使用时指定私有目录。

```sh
python build_monitor_samples.py --videos /private/videos --evidence /private/case-audit --output /private/workbench-samples
python build_monitor_samples.py --videos /private/videos --evidence /private/case-audit --output /private/workbench-samples --verify
```

- 视频目录提供 `fall01.mp4` 和 `adl01.mp4`。原始视频只读，构建前后核对 SHA-256。
- 复核目录包含 `manifest.json`、`input/{fall,adl}-trace.json`、`input/{fall,adl}-http.json`、`input/small.yaml` 和 `output/audit.json`。先在复核目录独立运行 `replay.py` 生成审核结果。清单校验输入文件及源视频，脚本按事件编号连接告警。
- 输出目录下各有 `fall`、`adl` 子目录，每个子目录包含 `video.mp4`、`poster.jpg` 和 `replay.json`。构建拒绝覆盖已有素材。`--verify` 检查现有数据的时间、帧数、决策内容、视频和封面摘要，不重新编码。
- 若工具未在 PATH 中，使用 `--ffmpeg` 和 `--ffprobe` 指定程序路径。

## 画面处理和时序

背景缩小至 448 × 252，轻微模糊、降低饱和度后恢复至 1280 × 720。每 5 帧计算一次遮蔽区域，合并该组及前后各 4 帧内所有人体框，左右各扩展至少 48 像素，上下各扩展至少 64 像素，按图像边界裁切。区域内使用从 48 × 27 像素最近邻放大的马赛克。窗口内完全缺少观测时，对整帧采用相同的马赛克。画面不烧录跟踪框，便于界面叠加、切换和核对。

输出为单视频流 H.264、yuv420p、MP4 faststart。删除音频、章节及源文件元数据。封面直接取自处理后的视频。两段视频均保留可变帧率，时基为 1/30000 秒。首帧源时间戳为 1000，回放逐帧时间为（原始 PTS − 1000）/ 30000。两片共 448 帧，转码后逐帧相对 PTS 偏差均为 0。

| 片段 | 视频帧数 | 轨迹观测数 | 时长 / 秒 | 封面帧号 | 无轨迹观测的帧号 |
|---|---:|---:|---:|---:|---|
| fall | 203 | 213 | 6.865533 | 117 | 94、105 |
| adl | 245 | 249 | 8.273533 | 54 | 49 |

## 回放字段和页面取值

- `source_sha256` 对应原片，`video_sha256` 与 `poster_sha256` 对应脱敏视频及封面。模型针对原片运行，回放不对马赛克画面重新推理。
- `frames[].id` 从 0 起算，`t` 为视频秒数。界面读取浏览器视频元素的 `currentTime`，选取最后一条满足 `t <= currentTime + 1e-6` 的记录。指定帧跳转可用 `currentTime = t + 0.001`，避免微秒舍入造成回退一帧。没有轨迹时 `tracks` 保持空数组。
- `tracks[].id` 仅在本次独立时序运行内有效，`box` 为原始画幅像素坐标 [x1, y1, x2, y2]。`label` 与 `score` 为当前姿态和检测置信度。`ratio`、`velocity` 为平滑宽高比和归一化垂直速度，向下为正。若两个编号的框恰好重合，不能据此推断人数。
- `events[].id` 为演示短编号，`eventId` 为完整模型运行的原始编号。`startFrame`、`endFrame` 及对应的 `startTime`、`endTime` 界定候选窗口。`readyFrame`、`readyTime` 为独立复算所得的复核图像齐备时刻。回放程序在此之前显示待判候选，到达这一帧后显示归档判断。
- `decidedAt` 保留完整模型运行的原始 UTC 时间。它与视频时间属于不同的时钟。不能将窗口起止、图像齐备或 UTC 日期之差当作告警延迟。两段视频的六条 `delivered` 全部为 false。
- `semantic` 是原语义结论，`phase` 在重复阳性时记为 `duplicate`，`alert` 以应用最终决策为准。`confidence` 为语义模型自评置信度，缺失时为 null。`reason` 是根据事件状态撰写的中文说明，原始决策理由见 `policyReasons` 和 `modelReason`。
- `keyframes` 按 before、during、after 给出实际可用的帧号，缺失角色不填。`contextFrames` 给出场景图帧号。`stableWindow` 依次为稳定窗开始、终点估计和确认帧，证据不足时为空。
- `reviewOrder` 保留原应用的决策写入顺序。跌倒视频的 S4 是 S1 的运动重检，S4 在第 178 帧取得补充场景图，先保留告警。S1 在第 192 帧取得补充场景图，重复告警受到抑制。通过 `parentId` 和 `duplicateOf` 可核对两条记录。日常活动中 A1 和 A2 均判为未跌倒。
