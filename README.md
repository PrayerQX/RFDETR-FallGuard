# RFDETR-FallGuard

An auditable fall-monitoring cascade built around official RF-DETR, class-agnostic person
tracking, temporal event confirmation, provider-agnostic semantic review, and application-owned
alerts.

## 多房间实时跌倒监测

在项目根目录运行 `.venv/bin/python -m app.workbench --port 19762`，通过本机或 SSH 隧道访问[实时监测](http://127.0.0.1:19762/)。

首页按区域管理本机摄像头与服务器预配置的 RTSP 设备。开始监测后，画面持续更新。系统先给出跨区域疑似提示，再将符合条件的正式告警列入待处置列表。摄像头默认采用快速研判模式，保留完整研判作为可选对照。录像和样例可从“录像复核”进入。详见[接入、计时与复核说明](docs/monitoring_zh.md)。

测试覆盖单、双路 RTSP 受控输入、跨区告警和会话释放。原始输入取自开发集录像。系统未验证实体摄像头长期在线、现场网络质量和外部通知送达。

原命令行与 Gradio 仍可使用。下方保留历史实验与运行环境说明。

历史工程验收记录更新于 **2026-11-12**：格式、Ruff、严格类型检查和 232 项测试通过；
123 段开发视频缓存回放及两个真实模型 HTTP 页面用例通过。源码快照、复现命令与验证边界见
[工程验证记录](docs/engineering_validation_20261112.md)。实验记录中的签认范围、
开发集对照、CAUCAFall 独立外部首测和冻结配置演示证据集中在
[2026-11-30 交付包](artifacts/final-delivery-20261130/README.md)。

## Windows / GTX 1080 Ti

本机开发检查使用 `.venv`；Small 和 Qwen 的 GPU 演示使用已经验证的独立
`.venv-1080ti`。旧 `.venv` 的 PyTorch 不支持本机 Pascal 架构，检测到 CUDA 不代表
该环境能运行 GPU 内核。环境检查会显示架构兼容性，检测器的 `auto` 模式在不兼容时
选择 CPU；显式要求不兼容的 CUDA 时会报告错误。

```powershell
.\.venv\Scripts\python.exe scripts\check_project.py --run-quality --output-json artifacts/project-health.json
.\.venv-1080ti\Scripts\python.exe app\gradio_app.py --config configs/runtime/1080ti-current-frozen.yaml --host 127.0.0.1 --port 7860
```

界面选择 **Real offline video** 后上传视频，权重输入框留空即可沿用配置中的 Small
微调检查点。该配置使用本地 Qwen，不需要 OpenAI 或 DeepSeek API。界面按唯一事件
展示结果；告警列表同时保留 `should_alert=false` 的不告警决策。
运行结束后可查看事件关键帧画廊，并下载该次运行的 `result.json`。同一界面的模型任务
依次执行，失败时会清空当前事件展示。Nano 可使用 `configs/runtime/1080ti-nano-full.yaml`。

`check_project.py` 默认只检查本地就绪状态；加 `--run-quality` 才执行格式、Ruff、严格
mypy、默认测试和编译检查。软件检查通过与正式实验就绪分别报告。标注主目录和开发
快照有冲突时只列出差异，不自动合并、确认标签或签认发布。完整源码改动也不会使历史
实验自动变成当前实现的有效指标。

训练环境复现见 `configs/runtime/1080ti-training-lock.txt` 和
`docs/1080ti_training_validation_20261018.md`。不要在旧环境上直接覆盖安装 GPU 包。

无需人工标签的工程检查可使用以下入口；输出目录需要是新的空目录。

```powershell
.\.venv\Scripts\python.exe scripts/smoke_ui.py --output-json artifacts/ui-check-new.json
.\.venv-1080ti\Scripts\python.exe scripts/profile_pipeline.py `
  --config configs/runtime/1080ti-full.yaml `
  --config configs/runtime/1080ti-nano-full.yaml `
  --manifest data/processed/gmdcsa24/manifest.json `
  --dataset-root data/raw/gmdcsa24/extracted/ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d `
  --video-id subject-1/fall/01 --video-id subject-1/adl/01 `
  --output-dir artifacts/engineering-profile-new
```

`profile_pipeline.py` 分别测量检测、检测加跟踪、时序和完整语义流程。报告包含解码与结束
收尾后的吞吐、帧耗时分位数、阶段耗时及显存；模型加载和检测器预热单独记录。
它仅允许 S1—S3 开发视频及本地语义服务，不读取人工标注，不解封 S4，也不替代正式
准确率或分组评估。`--max-frames` 可以限制处理的前缀，报告会保留该限制。

离线候选提取现在复用在线 ByteTrack、事件和关键帧规则，不再逐图重新选择最高置信度的人：

```powershell
.\.venv\Scripts\python.exe scripts/prepare_semantic_candidate_bundle.py `
  --all-development `
  --cache-report artifacts/full-rerun-1080ti-20261018/batch/report.json `
  --manifest data/processed/gmdcsa24/manifest.json `
  --dataset-root data/raw/gmdcsa24/extracted/ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d `
  --config configs/validation/gmdcsa24_semantic_high_recall_small.yaml `
  --weights checkpoints/small/checkpoint_best_total.pth `
  --output-dir artifacts/corrected-candidates-new
```

该命令要求检测缓存报告与原始清单、配置和权重哈希一致，并逐视频检查原始视频哈希、帧数
及缓存元数据。历史缓存缺少原始逐文件哈希时会明确保留这一来源限制。关键帧缺失会保留
缺失角色，语义请求只包含实际存在且哈希一致的图片，不把弱标签交给模型。

`scripts/build_candidate_review.py --help` 提供生成新候选复核页的入口，可选择附带与该批
图片严格匹配的 Qwen 报告。页面展示缺失时段、帧号和时间；笔记绑定输入哈希，下载后
仍需验证导入，不会覆盖现有人工记录。

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/check_environment.py
python scripts/run_pipeline.py \
  --mode mock \
  --config configs/profiles/development.yaml \
  --output-dir artifacts/mock-run
```

On the validated Legion runtime, install detector training support with:

```bash
python -m pip install 'rfdetr[train]==1.9.1'
```

Optional integrations are installed explicitly:

```bash
python -m pip install -e '.[rfdetr,tracking]'
python -m pip install -e '.[ui]'
python -m pip install -e '.[cloud]'
python -m pip install -e '.[local-vlm]'
```

Do not install/download a model merely to make a command appear successful. See
`BLOCKERS.md`, `IMPLEMENTATION_STATUS.md`, and `docs/PROJECT_SPEC.md` for evidence boundaries.

## What the mock command proves

The command exercises strict tracked detections, track history, second-based temporal features,
state transitions, one event lifecycle, bounded keyframe selection, Mock semantic assessment,
and application-owned alert output. It writes `events.jsonl`, `alerts.jsonl`, and selected person
crops. Output is visibly labeled `MOCK` and is not eligible for a formal benchmark.

## Real inference

Real commands never download weights implicitly. Supply an existing approved checkpoint:

```bash
python scripts/infer_image.py input.jpg \
  --model-variant small \
  --weights weights/official/rf-detr-small.pth \
  --output-json artifacts/image-detections.json \
  --output-image artifacts/image-annotated.jpg

python scripts/infer_video.py input.mp4 \
  --weights weights/rf-detr-small.pth \
  --output-jsonl artifacts/video-detections.jsonl \
  --output-video artifacts/video-annotated.mp4

python scripts/track_video.py input.mp4 \
  --weights weights/rf-detr-small.pth \
  --output-jsonl artifacts/tracks.jsonl

python scripts/run_pipeline.py \
  --mode real \
  --video input.mp4 \
  --weights weights/rf-detr-small.pth \
  --config configs/profiles/development.yaml \
  --output-dir artifacts/real-run \
  --ablation full
```

Official COCO-pretrained weights belong in `person_only` mode and only prove person detection.
`posture_multiclass` requires a fine-tuned checkpoint plus class metadata.

Repeat the hash-gated real GPU smoke check for each official model:

```bash
python scripts/validate_official_model.py data/smoke/bus.jpg \
  --variant nano --weights weights/official/rf-detr-nano.pth
python scripts/validate_official_model.py data/smoke/bus.jpg \
  --variant small --weights weights/official/rf-detr-small.pth
```

## Training and evaluation entry points

First normalize the extracted Roboflow COCO export into an independent copy. Export v1 contains
an unused duplicate `fallen` category and hierarchy metadata that RF-DETR 1.9.1 would interpret
incorrectly. Normalization preserves the raw export, records archive/annotation hashes and the
category mapping, then emits four flat contiguous categories:

```bash
python scripts/normalize_fallen_person.py \
  --source-dir data/raw/fallen-person \
  --output-dir data/processed/fallen-person/dataset \
  --source-archive 'data/raw/fallen-person-archive/Fallen Person.v1i.coco.zip'
```

Audit that normalized copy. The audit verifies images, annotations, class IDs, hashes, bounding
boxes, and cross-split exact/near duplicates, then emits the only class-order profile accepted by
the training gate:

```bash
python scripts/prepare_fallen_person.py \
  --dataset-dir data/processed/fallen-person/dataset \
  --output-dir data/processed/fallen-person
```

Detector training prints its resolved official parameter names by default and performs training
only with `--execute`. Nano and Small use the same audited class mapping and data:

```bash
python scripts/train_detector.py \
  --dataset-dir data/processed/fallen-person/dataset \
  --dataset-audit data/processed/fallen-person/audit.json \
  --config data/processed/fallen-person/posture_profile.yaml \
  --weights weights/official/rf-detr-nano.pth \
  --model-variant nano \
  --output-dir checkpoints/nano \
  --epochs 2 --batch-size 1 --grad-accum-steps 4 --execute

python scripts/train_detector.py \
  --dataset-dir data/processed/fallen-person/dataset \
  --dataset-audit data/processed/fallen-person/audit.json \
  --config data/processed/fallen-person/posture_profile.yaml \
  --weights weights/official/rf-detr-small.pth \
  --model-variant small \
  --output-dir checkpoints/small \
  --epochs 2 --batch-size 1 --grad-accum-steps 4 --execute

python scripts/evaluate_detector.py \
  --dataset-dir data/processed/fallen-person/dataset \
  --weights checkpoints/small/checkpoint_best_total.pth \
  --model-variant small \
  --split test \
  --output-json artifacts/training-validation/small-test-evaluation.json

python scripts/train_semantic_adapter.py \
  --config configs/qlora.yaml \
  --allow-external-blockers
```

Prepare the subject-isolated GMDCSA-24 manifests after its official archive is downloaded:

```bash
python scripts/prepare_gmdcsa24.py \
  --archive data/raw/gmdcsa24/GMDCSA24-v2.0.zip \
  --extract-dir data/raw/gmdcsa24/extracted \
  --output-dir data/processed/gmdcsa24
```

The fresh validation cycle uses the public CC BY 4.0 Figshare-Fall29 archive. Its immutable
subject split, candidate grid, and pass gates are predeclared in
`configs/validation/figshare_fall29_v1.yaml` before any pipeline result is inspected:

```bash
python scripts/prepare_figshare_fall29.py \
  --archive data/raw/figshare-fall29/VideoDataset.zip \
  --extract-dir data/raw/figshare-fall29/extracted \
  --output-dir data/processed/figshare-fall29

python scripts/generate_threshold_candidates.py \
  --base-config data/processed/fallen-person/posture_profile.yaml \
  --output-dir artifacts/validation/figshare-fall29-v1/candidates \
  --precision-grid-only
```

This cycle evaluated all 12 Nano/Small candidates on the same 48 development clips. Small at
detector confidence and ByteTrack activation 0.40 was selected with 24 TP, 0 FP, 0 FN, and 24 TN.
The frozen one-time 20-clip validation produced 9 TP, 0 FP, 1 FN, and 10 TN (recall 0.90,
specificity 1.00) and passed the predeclared gate without retuning. The confirmed profile is
`artifacts/validation/figshare-fall29-v1/frozen-profile.yaml`.

The locked group requires the matching confirmation and the complete partition:

```bash
python scripts/validate_grouped_pipeline.py \
  --config artifacts/validation/figshare-fall29-v1/frozen-profile.yaml \
  --manifest data/processed/figshare-fall29/manifest.json \
  --dataset-root data/raw/figshare-fall29/extracted/VideoDataset \
  --partition locked_test --all-videos --unlock-locked-test \
  --threshold-confirmation \
    artifacts/validation/figshare-fall29-v1/threshold-confirmation-migrated.json \
  --output-json artifacts/validation/figshare-fall29-v1/locked-test.json
```

The one-time full locked test evaluated all 374 clips from subjects 13, 14, 20, 22, and 29. It
produced 139 TP, 19 FP, 64 FN, and 152 TN: precision 0.8797, recall 0.6847, specificity 0.8889,
and F1 0.7701. The selected IDs exactly match the manifest partition, and the report binds the
confirmed checkpoint, parameters, manifest hash, Git commit, and implementation fingerprint.
These are internal subject-isolated clip metrics, not a claim of real-world generalization or
detection delay.

`migrate_threshold_confirmation.py` was used only to cross an audited JSON integer/string key
canonicalization fix. Its migration artifact proves an unchanged runtime-core hash and unchanged
model/threshold parameters; it neither reruns validation nor authorizes retuning.

The commands below retain the earlier GMDCSA-24 S1-S4 cycle as immutable historical evidence.
That cycle failed its S3 gate and must not be interpreted as the active confirmed profile.

The grouped runner requires an actual posture checkpoint and a config whose class order matches
checkpoint metadata. Generate the four stage-1 provisional candidates before looking at grouped
results. If stage 1 fails its declared gate, generate the bounded stage-2 precision expansion;
both operations still use S1-S2 only:

```bash
python scripts/generate_threshold_candidates.py \
  --base-config data/processed/fallen-person/posture_profile.yaml \
  --output-dir artifacts/validation/candidates

python scripts/generate_threshold_candidates.py \
  --base-config data/processed/fallen-person/posture_profile.yaml \
  --output-dir artifacts/validation/candidates-stage2 \
  --include-expanded-precision-grid
```

Run every generated candidate against the same deterministic S1-S2 subset for both Nano and
Small. The example below shows one of the eight runs; change only the candidate, variant, weights,
and output filename:

```bash
python scripts/validate_grouped_pipeline.py \
  --config artifacts/validation/candidates-stage2/precision_075.yaml \
  --manifest data/processed/gmdcsa24/manifest.json \
  --dataset-root data/raw/gmdcsa24/extracted/ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d \
  --weights checkpoints/nano/checkpoint_best_total.pth \
  --model-variant nano \
  --partition threshold_development \
  --output-json artifacts/validation/development-stage2/nano-precision_075.json
```

Freeze one candidate using S1-S2 only. Supply every development report with a repeated
`--development-report`; the strict defaults require recall 1.0 and zero false-positive clips and
will fail rather than silently relax the gate:

```bash
python scripts/select_thresholds.py \
  --development-report artifacts/validation/development-stage2/nano-precision_060.json \
  --development-report artifacts/validation/development-stage2/nano-precision_070.json \
  --development-report artifacts/validation/development-stage2/nano-precision_075.json \
  --development-report artifacts/validation/development-stage2/nano-precision_080.json \
  --development-report artifacts/validation/development-stage2/small-precision_060.json \
  --development-report artifacts/validation/development-stage2/small-precision_070.json \
  --development-report artifacts/validation/development-stage2/small-precision_075.json \
  --development-report artifacts/validation/development-stage2/small-precision_080.json \
  --output-lock artifacts/validation/threshold-lock.json \
  --output-config artifacts/validation/frozen-profile.yaml
```

Run the frozen winner once on S3, then confirm without retuning:

```bash
python scripts/validate_grouped_pipeline.py \
  --config artifacts/validation/frozen-profile.yaml \
  --manifest data/processed/gmdcsa24/manifest.json \
  --dataset-root data/raw/gmdcsa24/extracted/ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d \
  --partition threshold_validation \
  --output-json artifacts/validation/frozen-s3.json

python scripts/confirm_thresholds.py \
  --threshold-lock artifacts/validation/threshold-lock.json \
  --validation-report artifacts/validation/frozen-s3.json \
  --output-json artifacts/validation/threshold-confirmation.json
```

S4 remains inaccessible without the explicit unlock flag, the matching S3 confirmation artifact,
and `--all-videos`. Grouped reports contain clip-level metrics only; no detection-delay claim is
made without human-confirmed onset timestamps.

This is the historical grouped-test gate. On 2026-11-29 the reviewer confirmed that S4 material
had influenced tuning, so passing that gate would no longer make S4 an independent test. The
[evidence manifest](artifacts/final-delivery-20261130/evidence_manifest.json) lists the original
audit path. The project uses a separate external source for the independent evaluation.

On 2026-11-30, the frozen Small + ByteTrack + local Qwen pipeline completed a preregistered
CAUCAFall v4 external video test: 100/100 AVI files processed, 50 TP, 15 FP, 0 FN, 35 TN,
video-level F1 86.96% and specificity 70.00%. See the
[archived false-positive list](artifacts/final-delivery-20261130/tables/failure_cases.csv) and
[locked protocol](docs/external_test_protocol_locked_20261130.md). This video-level result is
not comparable to the S1-S3 development event-level F1, and the first test configuration has
not been tuned on CAUCAFall. The source-image overlap screen found no flagged near-duplicates;
upstream provenance remains an acknowledged limit.

The signed S1-S3 76-video development comparison on GTX 1080 Ti is recorded in the
[archived video-level table](artifacts/final-delivery-20261130/tables/video_results.csv).
Detector-only, detector + tracking, temporal, and full-cascade video-level F1 are
55.56%, 57.69%, 41.10%, and 88.24%, respectively. These are development results;
the full cascade's separate event-level F1 is 82.35%.
The [fixed-candidate Qwen comparison](artifacts/final-delivery-20261130/tables/video_results.csv)
compares the same 90 complete three-view candidates on those 76 videos: video-level F1 is
45.45% with the semantic gate bypassed and 93.75% with Qwen's final fall decision required.
The 60 incomplete-view candidates are excluded from this paired comparison.
The [archived Small/Nano comparison](artifacts/final-delivery-20261130/tables/video_results.csv)
ran both complete cascades on the same 76 development videos with the detector variant and
checkpoint as the only configuration changes. Both achieved video-level F1 88.24%, with two
different false-positive video decisions. Subject-stratified results are development diagnostics;
the [archive summary](artifacts/final-delivery-20261130/README.md) records the absence of an
independent leave-one-subject-out evaluation. The original per-video records, full signed
labels and the individual audit documents are not included in this source tree.

Detection AP is delegated to official RF-DETR evaluation. Event matching is available through
`fallguard.evaluation.event` and requires explicit temporal thresholds. The experiment profile
will reject formal benchmarking until validation-derived thresholds and posture class metadata
are supplied:

```bash
python scripts/benchmark.py \
  --mode formal \
  --config configs/profiles/experiment.yaml \
  --video input.mp4
```

For non-scientific timing of the benchmark harness itself:

```bash
python scripts/benchmark.py --mode engineering-mock
```

Formal ablations use `--ablation detector_only`, `detector_tracking`, `temporal`, or `full`.
The output separates sustained end-to-end FPS, per-stage latency/derived stage throughput,
video-time event-trigger latency, provider-reported latency/tokens, memory, and decode/UI/network
inclusion. Warm-up observations are reset before measured stage summaries.

## Gradio prototype

```bash
python -m pip install -e '.[ui]'
python app/gradio_app.py --host 127.0.0.1 --port 7860
python scripts/smoke_gradio.py
```

Upload and webcam inputs are processed as finite clips. This repository does not call that
continuous real-time monitoring. Real mode returns a friendly configuration error when no
checkpoint is present. Cloud images require both configuration and a per-session consent box.
The UI also exposes read-only model/GPU smoke reports, grouped dataset status, training/threshold
readiness, and API-key presence. API values are never rendered and refresh performs no network or
paid call.

Each finite-video pipeline must call `finish()` at EOF. Active events close at the last real
frame as `truncated`, with `right_censored=true`; this does not claim the person recovered.
Unreviewed confirmed events receive one final semantic attempt with available keyframes and
explicit missing-role metadata. Repeated `finish()` calls produce no duplicate review or alert.
The CLI's `events.jsonl` is an event-lifecycle log: group snapshots by `event_id` to count unique
events. The UI already returns one current record per event ID.

Resumable batch scripts bind new outputs to an implementation fingerprint. A missing or changed
fingerprint requires a fresh output directory. Historical reports, labels, checkpoints, and
locked-test results are retained; they are never silently relabeled as a new run.

## Quality commands

```bash
python -m pytest -q
python scripts/check_environment.py
python -m compileall -q src app scripts tests datasets
ruff check .
mypy src

python scripts/infer_image.py --help
python scripts/infer_video.py --help
python scripts/track_video.py --help
python scripts/run_pipeline.py --help
python scripts/train_detector.py --help
python scripts/prepare_fallen_person.py --help
python scripts/generate_threshold_candidates.py --help
python scripts/select_thresholds.py --help
python scripts/confirm_thresholds.py --help
python scripts/evaluate_detector.py --help
python scripts/benchmark.py --help
python scripts/train_semantic_adapter.py --help
```

Real cloud integration tests are excluded by default and additionally gated by:

```bash
RUN_PAID_API_INTEGRATION_TESTS=1 python -m pytest -m api
```

This opt-in may incur provider charges. It is never enabled by a health check.

## Documentation

- `docs/architecture.md`: module and dependency boundaries.
- `docs/temporal_design.md`: coordinate, unit, smoothing, timeout, and transition definitions.
- `docs/semantic_review.md`: provider capabilities, privacy, fallback, and alert ownership.
- `docs/evaluation_protocol.md`: one-to-one event matching and metric availability.
- `docs/rfdetr_adapter.md`: official API mapping and unsupported settings.
- `docs/qlora.md`: manifests, dry-run, and explicit execution boundary.
- `docs/privacy.md`: retention, logging, UI, and cloud consent.
- `docs/third_party_versions.md`: current API/version verification evidence.
