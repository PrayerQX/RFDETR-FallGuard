# Remaining Completion Gates

Updated: 2026-11-12. Software readiness and research acceptance are separate. The format,
lint and strict-type regressions identified on November 11 are repaired. Current quality
checks pass (232 tests, 2 paid tests deselected), all 123 S1-S3 videos pass cached replay,
and two real local-model Gradio HTTP cases pass. The current engineering source is frozen in
a verified local archive; see [validation evidence](docs/engineering_validation_20261112.md).

Use `python scripts/check_project.py --run-quality` to inspect the current state without
calling a paid API or modifying annotations. A passed software check and engineering snapshot
do not constitute a signed label release, formal experiment freeze or independent accuracy
claim. The older table below is retained only as historical context.

| Item | Current state | Evidence needed to complete |
|---|---|---|
| Authoritative development labels | BLOCKED_EXTERNAL | 123 development video decisions are human-confirmed; adjudicate 15 pending event rows and two missing positive-video events, reconcile main/snapshot differences and censoring, preserve the intentional open end for S2/fall/18 |
| Human-signed label release | BLOCKED_EXTERNAL | Freeze rules, included/excluded videos and matching thresholds; supply the signed release with matching file hashes |
| Final grouped experiments | PENDING_VALIDATED_LABELS | Use a signed label release and predeclared configuration/comparisons/ablations; bind new results to the engineering snapshot and model/data hashes. The October 28 full-run metrics remain historical development evidence |
| S4 test independence | BLOCKED_EXTERNAL | Audit existing S4 review material, access times, reviewers and model-selection history before claiming an independent test |
| Detection/alert delay | BLOCKED_EXTERNAL | Confirmed onset labels, actual trigger timestamps and checked video PTS; clip labels or frame-index error alone are insufficient |
| External real-world generalization | CONDITIONAL | An untouched real-scene cohort with reviewed labels, if this claim is part of delivery |
| Continuous monitoring | CONDITIONAL_NOT_IMPLEMENTED | Streaming, reconnection, async/backpressure and continuous-run acceptance, only if required |
| Cloud semantic service | OPTIONAL | Validate a selected provider only if included in delivery. The local-Qwen pipeline does not require either paid API test |
| QLoRA training | OPTIONAL | Released training labels, a selected local model and a training plan; zero-shot evaluation can finish without it |
| Project license | BLOCKED_EXTERNAL_FOR_LICENSING | The authorized owner chooses a license; this does not block local experiments |

The historical Fall29 locked test remains immutable: recall 0.6847 and F1 0.7701. It must not be
reused to choose new thresholds or presented as performance of the modified pipeline. Existing
lock hashes are not migrated across runtime behavior changes.

Supervision ByteTrack remains pinned at 0.30.0; its tests pass, with a known deprecation warning.
Future dependency migration should be a separately validated change.

## Historical blocker snapshot

| Item | State | Evidence needed to unblock |
|---|---|---|
| Project license | BLOCKED_EXTERNAL | User must explicitly choose a license before a `LICENSE` file is added |
| External real-world generalization | BLOCKED_EXTERNAL | A separately sourced, untouched elderly/real-scene cohort with reviewed labels. Fall29 confirms the threshold only inside its subject-isolated protocol; locked-test recall is 0.6847 and must not be improved by tuning on that test |
| Detection delay | BLOCKED_EXTERNAL | Human-confirmed fall-onset timestamps; GMDCSA-24 and Fall29 provide clip labels only |
| Local Qwen integration | BLOCKED_EXTERNAL | Explicit model selection/path, compatible dependencies, and enough GPU memory |
| Cloud semantic integration | BLOCKED_EXTERNAL | User-selected provider, API key, paid-test opt-in, and separate image privacy consent |
| Formal QLoRA training | BLOCKED_EXTERNAL | Curated labeled manifest, chosen local model, and explicit authorization for long GPU training |

The pinned Supervision ByteTrack deprecation warning is a known compatibility risk, not a current
runtime blocker: the real adapter integration tests pass on `supervision==0.30.0`.

Completed inputs are intentionally absent from this blocker list: the Fallen Person archive is
verified and normalized; Nano/Small posture checkpoints were trained and reloaded; GMDCSA-24 is
retained as a negative historical cycle; and Fall29 produced confirmed internal thresholds plus a
complete locked-test report. API keys are optional for the local cascade and were not configured
or called during this validation.
