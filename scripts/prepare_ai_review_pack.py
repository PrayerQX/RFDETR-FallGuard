#!/usr/bin/env python3
# ruff: noqa: RUF001
"""Build a read-only S1-S3 audit and human-review work pack from existing evidence."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from fallguard.evaluation.annotations import audit_annotations, read_jsonl, sha256

ROOT = Path(__file__).resolve().parents[1]
ANNOTATIONS = ROOT / "data/annotations/gmdcsa24-recovery-v2"
MANIFEST = ROOT / "data/processed/gmdcsa24/manifest.json"
HUMAN_ACTIONS = {
    "video_not_human_confirmed": "完整播放并确认动作性质、事件数和实际审核日期",
    "boundary_unconfirmed": "逐帧确认事件起止边界；无法确定时保留不确定",
    "event_not_human_confirmed": "确认或修正已有AI事件草稿，并记录实际复核人和日期",
    "missing_or_invalid_interval": "补充可确认的原始帧边界，禁止直接把AI建议当精确真值",
    "censoring_unconfirmed_or_present": "确认动作是否被片头、片尾或画面边缘截断",
    "onset_not_observable": "确认缺失起点的处置和评分排除范围",
    "rule_not_frozen": "确认最终标注规则版本，并复查该视频是否遵循同版规则",
    "confirmed_count_mismatch": "核对视频确认事件数与事件文件实际行数",
    "event_count_mismatch": "核对视频事件总数与事件文件实际行数",
    "fall_without_event": "裁决是否确有跌倒；确认后补事件，无法确认则保留不确定",
    "unresolved_segment": "裁决原记录中的不确定片段，保留处理理由",
    "review_date_precedes_ai_draft": "核实人工审核日期是否覆盖后续AI草稿；记录真实复核时间",
    "scoreable_flag_conflict": "前述问题处理后重新确认评分资格，当前标志不能作为放行依据",
}


def dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )


def resolve(path: str) -> Path:
    result = Path(path)
    return result if result.is_absolute() else ROOT / result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--visual-notes", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source_files = [
        ANNOTATIONS / name
        for name in (
            "video_reviews.jsonl",
            "ground_truth_events.jsonl",
            "uncertain_segments.jsonl",
            "annotation_rules.md",
        )
    ] + [MANIFEST, args.visual_notes]
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))["records"]
    expected = {r["video_id"]: r for r in manifest if r["subject_id"] in (1, 2, 3)}
    before = {str(p): sha256(p) for p in source_files}
    all_videos = read_jsonl(ANNOTATIONS / "video_reviews.jsonl")
    videos = [r for r in all_videos if r["video_id"] in expected]
    events = read_jsonl(ANNOTATIONS / "ground_truth_events.jsonl")
    uncertain = read_jsonl(ANNOTATIONS / "uncertain_segments.jsonl")
    audit = audit_annotations(all_videos, events, manifest, uncertain)
    for task in audit["video_queue"]:
        task["human_action"] = "；".join(HUMAN_ACTIONS.get(c, c) for c in task["issues"])
    dev_events = [r for r in events if r["video_id"] in expected]
    # Preserve embedded uncertainty as first-class derived records, without changing originals.
    expanded = [dict(r) for r in uncertain if r.get("video_id") in expected]
    seen = {
        (r.get("video_id"), r.get("start_frame"), r.get("end_frame_exclusive")) for r in expanded
    }
    for row in videos:
        for segment in row.get("uncertain_segments", []):
            key = (row["video_id"], segment.get("start_frame"), segment.get("end_frame_exclusive"))
            if key not in seen:
                expanded.append(
                    {**segment, "video_id": row["video_id"], "source": "embedded_video_record"}
                )
                seen.add(key)
    snapshot = out / "development-snapshot"
    snapshot.mkdir(exist_ok=True)
    jsonl(snapshot / "video_reviews.jsonl", videos)
    jsonl(snapshot / "ground_truth_events.jsonl", dev_events)
    jsonl(snapshot / "uncertain_segments.jsonl", expanded)
    (snapshot / "annotation_rules.md").write_bytes(
        (ANNOTATIONS / "annotation_rules.md").read_bytes()
    )

    evidence_errors: list[dict[str, Any]] = []
    evidence_paths: set[Path] = set()
    for row in [*videos, *dev_events]:
        for name in row.get("evidence_files", []):
            path = resolve(name)
            evidence_paths.add(path)
            if not path.is_file():
                evidence_errors.append(
                    {"kind": "missing_evidence", "path": str(path), "video_id": row["video_id"]}
                )
    raw_checks = []
    for row in videos:
        path = resolve(row["video_path"])
        record = expected[row["video_id"]]
        actual_hash = sha256(path) if path.is_file() else None
        raw_checks.append(
            {
                "video_id": row["video_id"],
                "exists": path.is_file(),
                "sha256": actual_hash,
                "matches_manifest": actual_hash == record["sha256"],
            }
        )
    visual_notes = json.loads(args.visual_notes.read_text(encoding="utf-8"))
    mapping_path = args.visual_notes.with_name("candidate-map.json")
    visual_mapping = {
        r["blind_id"]: r for r in json.loads(mapping_path.read_text(encoding="utf-8"))
    }
    before[str(mapping_path)] = sha256(mapping_path)
    candidates: list[dict[str, Any]] = []
    image_checks = []
    grouped_events: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in dev_events:
        grouped_events[event["video_id"]].append(event)
    for variant, suffix in (("small", ""), ("nano", "-nano")):
        bundle_path = (
            ROOT
            / f"artifacts/semantic/gmdcsa24-recovery-v2-eventwise{suffix}"
            / "semantic-candidate-manifest.json"
        )
        source_files.append(bundle_path)
        before[str(bundle_path)] = sha256(bundle_path)
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        for candidate in bundle["candidates"]:
            if candidate["video_id"] not in expected:
                raise ValueError("Candidate outside S1-S3 scope")
            blind_id = f"C{len(candidates) + 1:03}"
            original = visual_mapping[blind_id]
            if (
                original["candidate_id"] != candidate["candidate_id"]
                or original["model_variant"] != variant
                or original["images"] != candidate["images"]
            ):
                raise ValueError(f"Candidate or evidence changed since visual review: {blind_id}")
            decision, crop, coverage, reason = visual_notes[blind_id]
            refs = []
            missing_crops = []
            for role in ("before", "during", "after"):
                image_set = candidate["images"][role]
                if not image_set.get("person_crop"):
                    missing_crops.append(role)
                for kind in ("person_crop", "full_frame"):
                    ref = image_set.get(kind)
                    if ref:
                        path = resolve(ref["path"])
                        check = {
                            "candidate": blind_id,
                            "role": role,
                            "kind": kind,
                            "path": str(path),
                            "exists": path.is_file(),
                        }
                        if path.is_file():
                            with Image.open(path) as image:
                                check["dimensions_match"] = list(image.size) == [
                                    ref["width"],
                                    ref["height"],
                                ]
                                image.load()
                            check["sha256_matches"] = sha256(path) == ref["sha256"]
                        image_checks.append(check)
                        refs.append(str(path))
            source_events = grouped_events[candidate["video_id"]]
            candidates.append(
                {
                    "blind_id": blind_id,
                    "model_variant": variant,
                    "candidate_id": candidate["candidate_id"],
                    "video_id": candidate["video_id"],
                    "annotation_provenance": "AI_ASSISTED_DRAFT",
                    "ai_reviewer": "Codex",
                    "ai_reviewed_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
                    "ai_visual_decision": decision,
                    "ai_crop_quality": crop,
                    "ai_temporal_coverage": coverage,
                    "ai_same_person_across_frames": True,
                    "ai_reason": reason,
                    "ai_possible_ground_truth_event_ids": [
                        e["ground_truth_event_id"] for e in source_events
                    ],
                    "association_basis": "same_video_only_not_a_confirmed_temporal_match",
                    "missing_person_crops": missing_crops,
                    "evidence_files": refs,
                    "images": candidate["images"],
                    "reviewer": None,
                    "reviewed_at": None,
                    "review_status": "pending",
                    "human_review_completed": False,
                    "visual_decision": None,
                    "matched_ground_truth_event_id": None,
                    "same_person_across_frames": None,
                    "crop_quality": None,
                    "temporal_coverage": None,
                    "duplicate_candidate": None,
                    "reason": None,
                    "rule_version": "v0.1-draft",
                    "review_method": (
                        "AI viewed chronological crops and auxiliary full-frame contact sheets; "
                        "no Qwen predictions used. Not an independent blinded human review."
                    ),
                }
            )
    if set(visual_notes) != {r["blind_id"] for r in candidates}:
        raise ValueError("Visual note keys must exactly match candidate count")
    for row in candidates:
        row["same_branch_same_video_candidates"] = [
            r["candidate_id"]
            for r in candidates
            if r["model_variant"] == row["model_variant"]
            and r["video_id"] == row["video_id"]
            and r["candidate_id"] != row["candidate_id"]
        ]
    exact_groups: dict[str, list[str]] = defaultdict(list)
    for row in candidates:
        signature = (
            row["model_variant"]
            + ":"
            + ":".join(
                (row["images"][role].get("person_crop") or row["images"][role]["full_frame"])[
                    "sha256"
                ]
                for role in ("before", "during", "after")
            )
        )
        exact_groups[signature].append(row["candidate_id"])
    audit["same_branch_exact_input_duplicate_groups"] = [
        ids for ids in exact_groups.values() if len(ids) > 1
    ]
    jsonl(out / "candidate_reviews.jsonl", candidates)
    candidate_table = [
        "# 候选AI初审与人工待审清单",
        "",
        "本轮逐条查看30条候选的三帧输入及辅助全图。所有结论为AI建议，人工结论尚未填写。",
        "同视频事件列表仅提供定位线索，不是已确认的真值匹配。",
        "",
        "| 编号 | 分支 | 候选 | AI建议 | 裁剪 | 时间覆盖 | 观察及复核重点 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in candidates:
        candidate_table.append(
            f"| {row['blind_id']} | {row['model_variant']} | {row['candidate_id']} | "
            f"{row['ai_visual_decision']} | {row['ai_crop_quality']} | "
            f"{row['ai_temporal_coverage']} | {row['ai_reason']} |"
        )
    (out / "candidate_ai_review.md").write_text("\n".join(candidate_table) + "\n", encoding="utf-8")
    jsonl(out / "uncertain_segments_consolidated.jsonl", expanded)
    with (out / "human_review_queue.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = [
            "video_id",
            "subject_id",
            "recorded_status",
            "human_confirmed_record",
            "ai_draft_available",
            "event_rows",
            "needs_content_review",
            "issues",
            "human_action",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in audit["video_queue"]:
            writer.writerow({**row, "issues": ";".join(row["issues"])})
    content_count = sum(task["needs_content_review"] for task in audit["video_queue"])
    task_lines = [
        "# 逐视频人工复核任务",
        "",
        f"共{len(videos)}段。{len(videos) - content_count}段只待规则统一/评分资格复查；"
        f"其余{content_count}段存在内容审核事项。",
        "任务数有交叉，不应把45段待审视频、57条事件和30条候选相加当作独立视频数。",
        "",
        "| 视频 | 当前记录 | 内容需复核 | 具体操作 |",
        "| --- | --- | --- | --- |",
    ]
    for task in audit["video_queue"]:
        task_lines.append(
            f"| {task['video_id']} | {task['recorded_status']} | "
            f"{'是' if task['needs_content_review'] else '规则统一后复查'} | "
            f"{task['human_action']} |"
        )
    (out / "human_review_tasks.md").write_text("\n".join(task_lines) + "\n", encoding="utf-8")
    audit["source_sha256"] = before
    audit["snapshot_created_at"] = datetime.now(timezone(timedelta(hours=8))).isoformat()
    audit["raw_video_checks"] = raw_checks
    audit["evidence_file_count"] = len(evidence_paths)
    audit["missing_evidence"] = evidence_errors
    audit["candidate_image_checks"] = image_checks
    audit["candidate_ai_decisions"] = dict(Counter(r["ai_visual_decision"] for r in candidates))
    audit["consolidated_uncertain_segments"] = len(expanded)
    audit["source_files_unchanged_during_build"] = all(
        sha256(Path(p)) == value for p, value in before.items()
    )
    if not audit["source_files_unchanged_during_build"]:
        raise RuntimeError("Source changed during build; regenerate the work pack")
    dump(out / "audit.json", audit)
    release: dict[str, Any] = {
        "status": "draft",
        "signed_by": None,
        "signed_at": None,
        "label_version": None,
        "rule_version": "v0.1-draft",
        "included_video_ids": [],
        "excluded_videos": {},
        "sha256": {
            name: sha256(snapshot / name)
            for name in (
                "video_reviews.jsonl",
                "ground_truth_events.jsonl",
                "uncertain_segments.jsonl",
                "annotation_rules.md",
            )
        },
        "temporal_iou_min": None,
        "instructions": (
            "Human reviewer must resolve labels, freeze rules, select all inclusions/exclusions, "
            "recompute hashes and sign. Current hashes bind an unapproved snapshot."
        ),
    }
    dump(out / "review_signoff.template.json", release)
    (out / "review_signoff.template.md").write_text(
        "# 人工签认模板（未签认）\n\n规则版本：待确认\n\n标签版本：待填写\n\n"
        "审核人和日期：待填写\n\n范围：S1–S3 共123段；S4不在本包内。\n\n"
        "需记录：完整观看范围、AI辅助情况、边界裁决、冲突处理、排除视频及理由、复核范围。\n\n"
        "三帧候选判断不能替代完整视频真值；未知边界保持未知。\n\n"
        "配套JSON模板供评估入口校验，需实际确认后填写，不能把draft机械改成approved。\n",
        encoding="utf-8",
    )
    # All paths are local links; the HTML contains no network requests or model calls.
    ui_videos = []
    for row in videos:
        ui_videos.append(
            {
                **row,
                "video_url": resolve(row["video_path"]).as_uri(),
                "evidence_urls": [resolve(p).as_uri() for p in row.get("evidence_files", [])],
                "events": grouped_events[row["video_id"]],
                "audit": next(q for q in audit["video_queue"] if q["video_id"] == row["video_id"]),
            }
        )
    ui_candidates = []
    for row in candidates:
        images = {}
        for role, refs_by_kind in row["images"].items():
            images[role] = {
                kind: resolve(refs_by_kind[kind]["path"]).as_uri()
                if refs_by_kind.get(kind)
                else None
                for kind in ("person_crop", "full_frame")
            }
        ui_candidates.append({**row, "image_urls": images})
    payload = json.dumps(
        {
            "videos": ui_videos,
            "candidates": ui_candidates,
            "audit": audit["issues_by_code"],
            "source_video_reviews_sha256": before[str(ANNOTATIONS / "video_reviews.jsonl")],
        },
        ensure_ascii=False,
    ).replace("<", "\\u003c")
    template = (ROOT / "scripts/review_pack_template.html").read_text(encoding="utf-8")
    (out / "review.html").write_text(template.replace("__REVIEW_DATA__", payload), encoding="utf-8")
    raw_ok = sum(r["matches_manifest"] for r in raw_checks)
    image_ok = sum(
        bool(r.get("sha256_matches") and r.get("dimensions_match")) for r in image_checks
    )
    ai_counts = json.dumps(audit["candidate_ai_decisions"], ensure_ascii=False)
    report_lines = [
        "# AI辅助工作包：机器检查结果",
        "",
        f"生成时间：{audit['snapshot_created_at']}。本包为只读来源快照与待复核建议。",
        "",
        "## 可直接使用",
        "",
        f"- S1–S3 开发快照：{len(videos)}条视频、{len(dev_events)}条事件记录；"
        "仅用于继续审核，未发布真值。",
        f"- 原视频哈希校验：{raw_ok}/{len(raw_checks)}与原manifest一致。",
        f"- 候选图像：{len(image_checks)}个引用；哈希和尺寸通过{image_ok}个。",
        f"- 原有证据图路径：{len(evidence_paths)}个，缺失记录{len(evidence_errors)}条。",
        "- human_review_queue.csv：逐视频问题清单，可在Excel中打开。",
        "- review.html：视频/候选复核导航，人工笔记可下载；AI建议默认折叠。",
        "- review_signoff.template.md/json：未签认模板。",
        "",
        "## 仍需人工审核",
        "",
        f"- 视频状态：{json.dumps(audit['recorded_review_status'], ensure_ascii=False)}。",
        f"- 30条候选AI初判：{ai_counts}；人工字段全部待填。",
        f"- 汇集原记录内不确定片段：{len(expanded)}条。",
        "- 全部规则仍为草案；正式指标须等规则和标签签认后计算。",
        "",
        "## 检查发现（同一视频可有多项）",
        "",
        "| 检查代码 | 条数 |",
        "| --- | ---: |",
        *[f"| {code} | {count} |" for code, count in audit["issues_by_code"].items()],
        "",
        "## 来源与边界",
        "",
        "开发源文件含S4记录，本包按manifest生成仅S1–S3的派生快照；未修改源文件或读取S4图像。",
        "原目录已有S4图像和标注材料，不能仅根据旧协议文字继续声称S4未被查看；需由负责人核对历史解封及使用记录。",
        "原有AI标注直接引用已有证据，本轮未重新完整观看123段视频；新增视觉初审范围为30条候选。",
        "AI关联建议仅依据同视频已有事件列表，尚未确认人物、时间匹配或重复关系。",
        "本包不能直接作为正式准确率、召回率、延迟或训练标签。audit.json保存来源哈希及逐项证据。",
        "",
    ]
    (out / "README.md").write_text("\n".join(report_lines), encoding="utf-8")
    dump(
        out / "output_checksums.json",
        {
            str(p.relative_to(out)): sha256(p)
            for p in out.rglob("*")
            if p.is_file() and p.name != "output_checksums.json"
        },
    )
    print(
        json.dumps(
            {
                "output": str(out),
                "videos": len(videos),
                "candidates": len(candidates),
                "issues": audit["issues_by_code"],
                "raw_hash_ok": sum(r["matches_manifest"] for r in raw_checks),
            },
            ensure_ascii=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
