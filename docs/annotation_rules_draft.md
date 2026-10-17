# GMDCSA24 跌倒事件与候选审核规则草案

版本：v0.1-draft  
日期：2026-09-28  
状态：待学生修改，试标后冻结；不代表已完成人工确认  
标注人：待填写；复核人：待填写；冻结日期：待填写

本规则配套 docs/manual_decisions.md，先独立完整观看原视频建立真值，再审核模型候选输入。第一轮不看模型预测、置信度、Qwen 理由或候选提示。数据目录中的 Fall/ADL 仅是来源标签，不能替代观察；能隐藏时使用编号播放列表。

## 一 三种标签及适用对象

| 标签 | 可操作定义 | 例子 |
| --- | --- | --- |
| fall | 可观察到失衡或非正常失去身体支撑，身体向较低支撑面下落形成跌倒动作 | 向前、向后或侧向跌倒；受控数据中的明确模拟跌倒 |
| not_fall | 证据充分表明是正常自主姿态变化，没有本规则定义的跌倒动作 | 主动坐下、弯腰拾物、下蹲、正常躺床、正常起身 |
| uncertain | 证据不能可靠区分以上两者 | 严重遮挡、缺失动作过程、关键人物出画、仅见静态倒地 |

标签描述可观察动作，不推断主观意图、疾病、伤情或演员是否真的受伤。知道是受控演示，不构成 not_fall 理由；同样，数据集写着 Fall 也不自动构成 fall。快速躺下仍需依据支撑与动作连续性区分，不能只凭速度或水平姿态。

完整视频标签与三帧 visual_decision 分别填写。完整视频有 fall，三帧仍可能 uncertain；两者不应相互覆盖。视频标签建议为：至少一个明确 fall 时为 fall；无明确 fall 且有无法裁决片段时为 uncertain；只有完整观察并排除跌倒后才为 not_fall。视频含 fall 和不确定区域时，仍保留后者及评分限制。

## 二 时间与事件边界

- 使用原视频帧号，从 0 开始，不使用播放器墙钟或推理耗时。
- `start_frame`：首次可观察到失衡并开始非正常下落的帧；不取站立准备帧、模型首次报警帧或最明显倒地帧。
- `end_frame_exclusive`：下落结束并进入稳定支撑状态的第一帧。建议以随后 0.5 秒没有继续明显下落确认“稳定”，边界仍放在稳定开始帧，不延后 0.5 秒。这是待试标确认的统一操作规则。
- 区间 `[start_frame, end_frame_exclusive)` 只覆盖本次下落过程，终点所指的稳定帧不属于下落区间。必须满足 `0 ≤ start < end ≤ 总帧数`。
- 例如第 42 帧开始下落，第 61 帧开始稳定，记录 `[42,61)`；30 FPS 固定帧率下为 `[1.4,2.0333…)` 秒。示例不是实际数据标签。
- 跌倒后的躺卧与起身可单独记录状态区间/观察备注，不把持续躺卧无限接入下落事件。
- 视频时间优先使用核验后的帧时间戳；恒定帧率且时间戳一致时可按 frame/fps 换算。变帧率或时间戳异常须由工具处理，不能按近似 FPS 声称精确延迟。

稳定判据无法满足时记录边界不确定；不要自动取视频末尾当作已观察到的结束。结束边界等于总帧数只表示文件末尾边界，并非存在该编号的图像帧。

## 三 易混情况的统一处置

| 情况 | 记录规则 |
| --- | --- |
| 开头已倒地 | 标记 already_down_at_start；未看到下落则不虚构起点、不建立完整跌倒真值；静态倒地状态可单独记录 |
| 下落已在进行中才入画 | 可确认动作时记录 fall、onset_observable=false 和左截断；未知起点留空 |
| 下落中视频结束 | 能确认则 fall 加右截断，真实终点留空；否则 uncertain |
| 临近结尾已落地但不足 0.5 秒稳定观察 | fall 可保留，end 边界待裁决，不伪造后续稳定证据 |
| 遮挡前后姿态改变 | 无足够连续动作证据时 uncertain，不靠“后来躺着”补出跌倒 |
| 跌倒后滚动、挣扎、短暂撑起又落回 | 同一过程，未恢复独立稳定支撑时不另建事件 |
| 起身后再次跌倒 | 已恢复可辨认的稳定支撑并出现新的失衡下落，建立新事件；不按固定时间间隔机械切分 |
| 扶稳未倒、踉跄后恢复 | not_fall，备注 near_fall；若明显失去支撑跌落到较低支撑面，再按 fall 判断 |
| 跌坐到椅子/床 | 依据失衡和失去支撑过程判断，支撑面不必是地面；主动坐/躺则 not_fall |
| 多人 | 每人分配视频内人工 person_local_id，分别标事件；不复制模型 track_id |
| 镜头切换或画面跳变 | 标记 discontinuity，不把切换造成的位置变化当作动作；跨切换不可判则 uncertain |
| 同一跌倒触发多个候选 | 一个真实事件，多个候选均关联它；重复预测在一对一匹配后按 FP 处理，不复制真值 |

截断 fall 可用于可判定的视频级分析，但缺完整边界时不进入本版完整区间事件主指标；缺起点不计算起点误差和告警延迟。

## 四 完整视频标注流程

1. S1–S3 的 123 段全部完整观看，包含无事件视频；不能只看模型找到的 12 段或候选时间段。
2. 首轮记录人物、可读性、遮挡、切换、跌倒次数与疑似区间。
3. 逐帧检查每次动作并填写边界；同视频内真值按发生顺序编号，如 video_id#gt-1。
4. 看不清的边界保留可能范围，如 onset_min_frame / onset_max_frame；准确 start 留空并写明原因，不任意取中点伪装精确值。
5. 完整看过且无事件的可判定视频记录 event_count=0，不生成虚假的事件行；若仍有未裁决动作，事件总数可留空，并另记 confirmed_event_count。
6. 独立真值初稿保存版本后再审核候选。后续纠错记录理由与版本，不能为了贴合模型结果改标签。

## 五 候选关键帧审核流程

1. 使用 `(model_variant, candidate_id)` 联合标识候选，防止 Nano 与 Small 同名覆盖。
2. 先看实际送入语义模型的图片，按时序给出 visual_decision 与一句观察理由，不看 Qwen 回答。
3. 若模型只收到裁剪图，辅助全图用于检查身份和裁剪质量，不反向污染“仅凭输入能否判断”的结论；另记辅助观察。
4. 检查 same_person_across_frames、crop_quality、temporal_coverage：人物是否一致，关键身体部分是否完整，关键帧是否覆盖下落动作。
5. 对照已独立建立的完整视频真值，填写 matched_ground_truth_event_id；无对应真值填 null。未解决的关联冲突标为 needs_adjudication，不强行匹配。
6. 重复候选保留全部记录，填写 duplicate_candidate 和同一真值 ID。Small 16 条、Nano 14 条只是首批，后续三折新增候选同样审核。

## 六 评分纳入与排除

为避免只删困难正例，本版建议完整区间事件主指标仅纳入已完整观看、所有相关动作可裁决且所有 fall 边界完整的视频。同一被排除视频的真值、预测和时长同步排除，另报视频数、时长、已确认跌倒数及排除原因；仍可单独报告该视频可判定的视频级结果或案例。不得只排除该视频漏检的真值，却保留命中的预测。

所有分支使用同一个预先冻结的纳入清单。未审核 pending 不能当作 uncertain，更不能当作负例。负视频须全程可判定；全视频内出现无法解释的疑似动作则不算明确负视频。完整范围的结果与排除后的主指标并列注明覆盖率，避免隐去困难样本。

主匹配建议为 tIoU ≥ 0.30、同源同人物、一对一，不启用 OR 起点容差；该建议在规则确认和开发试标阶段审核后冻结。现有匹配器只支持轨迹 ID 检查，人工身份映射及本文件的排除规则需要补接，不能仅改配置宣称已支持。事件指标分别以候选事件、最终告警为预测单位，不能互换。

零分母报告 N/A 与原因。没有正例不能把召回写成 100%；有正例、有预测但无匹配时 F1 应为 0；现有工具边界行为须在接入时核对。三帧 uncertain 保留并报告比例，不从整条级联结果中删除；模型 abstain/失败按实际告警策略产生 TP/FP/FN，另报覆盖率。

## 七 建议保存字段

以下为新的人工作业格式，尚不是现有程序已经实现的导入 schema。未知值使用 null，原因写入 notes；后续由工具转换和校验，不直接覆盖原始 manifest。

| 文件 | 粒度 | 建议字段 |
| --- | --- | --- |
| video_reviews.jsonl | 每视频一条 | video_id、subject_id、relative_path、reviewer、reviewed_at、watched_full_video、video_decision、review_status、event_count、confirmed_event_count、scoreable_event_main、exclusion_reason、rule_version、notes |
| ground_truth_events.jsonl | 每个明确跌倒一条，含截断事件 | ground_truth_event_id、video_id、person_local_id、start_frame、end_frame_exclusive、onset_observable、boundary_uncertain、left_censored、right_censored、reviewer、rule_version、notes |
| uncertain_segments.jsonl | 每个未裁决片段一条，建议新增 | video_id、person_local_id、可见片段起止帧、uncertainty_reason、review_status、reviewer、rule_version |
| candidate_reviews.jsonl | 每模型每候选一条 | model_variant、candidate_id、video_id、visual_decision、matched_ground_truth_event_id、same_person_across_frames、crop_quality、temporal_coverage、duplicate_candidate、reason、review_status、reviewer、reviewed_at、rule_version |
| review_signoff.md | 每次标签发布一份 | 规则版本、标签版本、范围、审核人、复核范围、争议及排除数量、适用指标、签认日期 |

review_status 建议取 pending、reviewed、needs_adjudication；审核完成但证据不足的 uncertain 可标 reviewed，理由必须保留。质量项可取 good、bad、uncertain；人物一致性可取 true、false、null。

## 八 试标 复核与冻结

先从 S1–S3 选 8–12 段做试标，覆盖跌倒、坐下/躺下、重复动作和边界案例，不能依据模型分数挑“好标”的样本。修订后把试标样本按同版规则复查，再扩大标注。

建议复核全部 uncertain、截断、多事件和多人案例，并抽查至少 10% 的其余已明确视频；这是本稿建议，不是学校硬性要求。优先第二人独立复核；只有一人时安排间隔复看，并如实注明不构成独立双人一致性验证。

冻结前核对：S1 32 段、S2 48 段、S3 43 段均有视频记录；事件 ID 唯一；帧边界合法；零事件记录完整；不确定项有处置；候选关联一致；所有记录指向同一规则版本。数量以当前 manifest 校验为准。

S4 单独保存到 data/annotations/gmdcsa24-locked-s4，执行相同冻结规则。不得为 S4 调整事件定义、评分门槛或模型参数。发现规则缺陷应保留原评估并标明修订分析，不能把修订后的重跑当作第一次独立测试。

规则确认后发布 v1.0；修订必须记录日期、原因、影响样本及是否需要重标。data/ 已被 Git 忽略，人工记录须另行备份；本规则同时在 docs/annotation_rules_draft.md 留存便于版本管理的副本，修改时同步，两份不得各自演变。
