#!/usr/bin/env python3
# ruff: noqa: E501,RUF001
"""Build a hash-bound reviewer for the current endpoint/dedup acceptance run."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fallguard.implementation_fingerprint import execution_fingerprint

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"Expected an object at {path}:{number}")
        rows.append(value)
    return rows


def resolve_evidence(path_value: str, expected_sha256: str) -> Path:
    path = Path(path_value).resolve()
    if not path.is_relative_to(ROOT) or not path.is_file() or sha256(path) != expected_sha256:
        raise ValueError(f"Evidence path or hash mismatch: {path}")
    return path


def evidence_views(event: dict[str, Any]) -> list[dict[str, Any]]:
    views: list[dict[str, Any]] = []
    metadata = event["metadata"]
    if metadata.get("five_view_status") == "verified":
        before = resolve_evidence(
            metadata["five_view_before_path"], metadata["five_view_before_sha256"]
        )
        views.append(
            {
                "role": "前场景",
                "frame": int(before.stem.rsplit("-", 1)[-1]),
                "url": before.as_uri(),
            }
        )
    for frame in event["keyframes"]:
        reference = frame.get("person_crop") or frame.get("full_frame")
        if reference is None:
            continue
        path = resolve_evidence(reference["path"], reference["sha256"])
        views.append({"role": frame["role"], "frame": frame["frame_id"], "url": path.as_uri()})
    if metadata.get("five_view_status") == "verified":
        after = resolve_evidence(
            metadata["five_view_after_path"], metadata["five_view_after_sha256"]
        )
        views.append(
            {
                "role": "后场景",
                "frame": int(after.stem.rsplit("-", 1)[-1]),
                "url": after.as_uri(),
            }
        )
    return views


def positive_before_dedup(alert: dict[str, Any]) -> bool:
    return (
        alert["should_alert"] is True or alert.get("suppressed_duplicate_of_event_id") is not None
    )


def build_rows(
    online: dict[str, Any],
    records: dict[str, dict[str, Any]],
    order: dict[str, int],
    scoring_ids: set[str],
    labels_by_video: dict[str, dict[str, Any]],
    truth_by_video: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    dataset = (
        ROOT
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
    ).resolve()
    rows: list[dict[str, Any]] = []
    for video in online["videos"]:
        video_id = video["video_id"]
        source = (dataset / records[video_id]["relative_path"]).resolve()
        if (
            not source.is_relative_to(dataset)
            or not source.is_file()
            or sha256(source) != records[video_id]["sha256"]
        ):
            raise ValueError(f"Source video mismatch: {video_id}")
        events = {event["event_id"]: event for event in video["events"]}
        alerts = {alert["event_id"]: alert for alert in video["alerts"]}
        if len(events) != len(video["events"]) or set(events) != set(alerts):
            raise ValueError(f"Event/alert coverage mismatch: {video_id}")
        grouped: dict[str, list[dict[str, Any]]] = {}
        for event in video["events"]:
            parent_id = str(event["metadata"].get("parent_event_id") or event["event_id"])
            grouped.setdefault(parent_id, []).append(event)
        positive_groups = {
            str(event["metadata"].get("parent_event_id") or event["event_id"])
            for event in video["events"]
            if positive_before_dedup(alerts[event["event_id"]])
        }
        track_count = len({events[parent]["track_id"] for parent in positive_groups})
        for parent_id in sorted(
            positive_groups, key=lambda key: (events[key]["start_frame"], events[key]["track_id"])
        ):
            parent = events[parent_id]
            members = sorted(
                grouped[parent_id], key=lambda item: (item["start_frame"], item["event_id"])
            )
            if any(
                (member["source_id"], member["session_id"], member["track_id"])
                != (parent["source_id"], parent["session_id"], parent["track_id"])
                for member in members
            ):
                raise ValueError(f"Parent/child scope mismatch: {parent_id}")
            positive_members = [
                member for member in members if positive_before_dedup(alerts[member["event_id"]])
            ]
            retained = [
                member for member in positive_members if alerts[member["event_id"]]["should_alert"]
            ]
            suppressed = [
                member
                for member in positive_members
                if alerts[member["event_id"]].get("suppressed_duplicate_of_event_id") is not None
            ]
            metadata = parent["metadata"]
            endpoint_status = metadata.get("fall_end_estimate_status", "not_recorded")
            endpoint_frame = metadata.get("fall_end_frame_exclusive_estimate")
            if (endpoint_status == "estimated") != (type(endpoint_frame) is int):
                raise ValueError(f"Invalid endpoint state: {parent_id}")
            retained_after_stability = any(
                any(
                    "possible separate event" in reason
                    for reason in alerts[item["event_id"]]["reasons"]
                )
                for item in retained
            )
            member_rows = []
            for member in members:
                alert = alerts[member["event_id"]]
                assessment = alert.get("semantic_assessment") or {}
                member_rows.append(
                    {
                        "event_id": member["event_id"],
                        "start_frame": member["start_frame"],
                        "kind": member["metadata"].get("candidate_kind", "original"),
                        "semantic_decision": assessment.get("decision", "none"),
                        "retained_alert": alert["should_alert"],
                        "suppressed_duplicate": alert.get("suppressed_duplicate_of_event_id")
                        is not None,
                        "views": evidence_views(member),
                    }
                )
            scoring_scope = video_id in scoring_ids
            priority = (
                endpoint_status != "estimated"
                or len(suppressed) > 0
                or len(retained) > 1
                or track_count > 1
                or retained_after_stability
            )
            video_decision = labels_by_video[video_id]["video_decision"]
            truth_rows = truth_by_video.get(video_id, [])
            endpoint_suggestion = "unavailable"
            endpoint_reason = "系统没有给出结束帧"
            if endpoint_status == "estimated":
                endpoint_suggestion = "uncertain"
                endpoint_reason = "需看视频确认稳定阶段"
                if video_decision == "fall" and len(truth_rows) == 1:
                    truth_end = truth_rows[0].get("end_frame_exclusive")
                    if type(truth_end) is int:
                        error_frames = endpoint_frame - truth_end
                        tolerance_frames = 0.5 * records[video_id]["fps"]
                        if abs(error_frames) <= tolerance_frames:
                            endpoint_suggestion = "reasonable"
                        elif error_frames < 0:
                            endpoint_suggestion = "early"
                        else:
                            endpoint_suggestion = "late"
                        endpoint_reason = (
                            f"系统终点相对人工终点 {error_frames:+d} 帧；仍需观看原视频确认"
                        )
            person_suggestion = "target" if track_count == 1 else "uncertain"
            person_reason = (
                "该视频只有一个阳性轨迹组；仍需确认框内人物"
                if track_count == 1
                else "同视频存在多个阳性轨迹，需检查是否为ID切换"
            )
            episode_suggestion = "one" if video_decision == "fall" else "not_fall"
            physical_label_suggestion = "fall-1" if video_decision == "fall" else "not-fall-1"
            rows.append(
                {
                    "video_id": video_id,
                    "video_number": order[video_id],
                    "video_url": source.as_uri(),
                    "fps": records[video_id]["fps"],
                    "total_frames": records[video_id]["frames"],
                    "episode_id": parent_id,
                    "track_id": parent["track_id"],
                    "parent_start_frame": parent["start_frame"],
                    "first_positive_frame": min(item["start_frame"] for item in positive_members),
                    "endpoint_frame_exclusive": endpoint_frame,
                    "endpoint_confirmed_at_frame": metadata.get("fall_end_confirmed_at_frame"),
                    "endpoint_status": endpoint_status,
                    "retained_positive_count": len(retained),
                    "suppressed_positive_count": len(suppressed),
                    "positive_track_count_in_video": track_count,
                    "retained_after_stability": retained_after_stability,
                    "scoring_scope": scoring_scope,
                    "priority": priority,
                    "ai_suggestion": {
                        "person": person_suggestion,
                        "person_reason": person_reason,
                        "episode": episode_suggestion,
                        "episode_reason": (
                            "人工视频结论为跌倒；需确认本事件组是否对应该次跌倒"
                            if video_decision == "fall"
                            else "人工视频结论为未跌倒，因此阳性候选是误报"
                        ),
                        "physical_event_label": physical_label_suggestion,
                        "endpoint": endpoint_suggestion,
                        "endpoint_reason": endpoint_reason,
                    },
                    "members": member_rows,
                }
            )
    rows.sort(key=lambda item: (item["video_number"], item["track_id"], item["parent_start_frame"]))
    return rows


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--online",
        type=Path,
        default=ROOT / "artifacts/event-acceptance-20261126/online-all/online-report.json",
    )
    parser.add_argument(
        "--proposal",
        type=Path,
        default=ROOT / "artifacts/event-review-20261119/评分规则建议.json",
    )
    parser.add_argument(
        "--confirmation",
        type=Path,
        default=ROOT / "artifacts/event-review-20261119/评分规则确认记录.json",
    )
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "data/processed/gmdcsa24/manifest.json"
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=ROOT / "artifacts/ai-assistance/20261017/development-snapshot/video_reviews.jsonl",
    )
    parser.add_argument(
        "--events",
        type=Path,
        default=ROOT
        / "artifacts/ai-assistance/20261017/development-snapshot/ground_truth_events.jsonl",
    )
    parser.add_argument(
        "--run-script-snapshot",
        type=Path,
        help="Exact validation entry-point bytes used by the run; defaults to the working copy",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Choose a new or empty output directory")
    output_dir.mkdir(parents=True, exist_ok=True)

    online = load_json(args.online)
    proposal = load_json(args.proposal)
    confirmation = load_json(args.confirmation)
    manifest = load_json(args.manifest)
    labels = load_jsonl(args.labels)
    ground_truth_events = load_jsonl(args.events)
    base_config = ROOT / "configs/validation/gmdcsa24_semantic_high_recall_small.yaml"
    checkpoint = ROOT / "checkpoints/small/checkpoint_best_total.pth"
    qwen_config = ROOT / "weights/vlm/Qwen3.5-4B/config.json"
    qwen_manifest = ROOT / "weights/vlm/Qwen3.5-4B/download-manifest.json"
    run_script = (
        args.run_script_snapshot.resolve()
        if args.run_script_snapshot is not None
        else ROOT / "scripts/validate_integrated_motion_online.py"
    )
    if (
        not run_script.is_relative_to(ROOT)
        or run_script.name != "validate_integrated_motion_online.py"
    ):
        raise ValueError("Run script snapshot must stay inside the project and keep its file name")
    if (
        online.get("status") != "passed"
        or online.get("expected_videos") != 123
        or len(online.get("videos", [])) != 123
        or online.get("manifest_sha256") != sha256(args.manifest)
        or online.get("base_config_sha256") != sha256(base_config)
        or online.get("checkpoint_sha256") != sha256(checkpoint)
        or online.get("qwen_config_sha256") != sha256(qwen_config)
        or online.get("execution_fingerprint") != execution_fingerprint(ROOT, run_script)
    ):
        raise ValueError("Run completeness or implementation provenance mismatch")
    if (
        confirmation.get("status") != "approved_scoring_scope_and_matching_only"
        or confirmation.get("approved_proposal_sha256") != sha256(args.proposal)
        or proposal.get("counts") != {"included": 76, "fall": 15, "not_fall": 61, "excluded": 47}
        or len(proposal.get("included_videos", [])) != 76
        or len(proposal.get("excluded_videos", [])) != 47
    ):
        raise ValueError("Confirmed scoring proposal mismatch")
    expected_label_sha = confirmation["input_sha256"].get(
        "artifacts\\ai-assistance\\20261017\\development-snapshot\\video_reviews.jsonl"
    )
    if expected_label_sha != sha256(args.labels):
        raise ValueError("Video labels changed after scoring confirmation")
    expected_event_sha = confirmation["input_sha256"].get(
        "artifacts\\ai-assistance\\20261017\\development-snapshot\\ground_truth_events.jsonl"
    )
    if expected_event_sha != sha256(args.events):
        raise ValueError("Event labels changed after scoring confirmation")

    records = {
        record["video_id"]: record
        for record in manifest["records"]
        if record["subject_id"] in (1, 2, 3)
    }
    order = {row["video_id"]: number for number, row in enumerate(labels, 1)}
    labels_by_video = {row["video_id"]: row for row in labels}
    truth_by_video: dict[str, list[dict[str, Any]]] = {}
    for row in ground_truth_events:
        truth_by_video.setdefault(row["video_id"], []).append(row)
    videos = {video["video_id"]: video for video in online["videos"]}
    if len(records) != 123 or set(records) != set(order) or set(records) != set(videos):
        raise ValueError("S1-S3 video scope mismatch")
    for video_id, video in videos.items():
        if (
            video.get("status") != "passed"
            or video.get("frames") != records[video_id]["frames"]
            or video.get("semantic_unavailable_alerts") != 0
            or video.get("five_view_provider_errors") != 0
        ):
            raise ValueError(f"Incomplete video result: {video_id}")

    qwen_download = load_json(qwen_manifest)
    for item in qwen_download["files"]:
        path = qwen_manifest.parent / item["path"]
        if (
            not path.is_file()
            or path.stat().st_size != item["bytes"]
            or sha256(path) != item["sha256"]
        ):
            raise ValueError(f"Qwen model file mismatch: {item['path']}")

    scoring_ids = set(proposal["included_videos"])
    rows = build_rows(online, records, order, scoring_ids, labels_by_video, truth_by_video)
    official_rows = [row for row in rows if row["scoring_scope"]]
    if len(rows) != 74 or len(official_rows) != 21:
        raise ValueError(
            f"Unexpected positive episode counts: all={len(rows)}, official={len(official_rows)}"
        )

    source_hashes = {
        str(path.resolve().relative_to(ROOT)): sha256(path)
        for path in (
            args.online,
            args.proposal,
            args.confirmation,
            args.manifest,
            args.labels,
            args.events,
            base_config,
            checkpoint,
            qwen_config,
            qwen_manifest,
            run_script,
        )
    }
    summary = {
        "status": "awaiting_human_event_review",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_status": online["status"],
        "videos_completed": len(online["videos"]),
        "run_wall_seconds": online["wall_seconds"],
        "device_sampled_peak_used_mib": online["device_sampled_peak_used_mib"],
        "semantic_unavailable_alerts": sum(
            video["semantic_unavailable_alerts"] for video in online["videos"]
        ),
        "five_view_provider_errors": sum(
            video["five_view_provider_errors"] for video in online["videos"]
        ),
        "alert_decisions": sum(len(video["alerts"]) for video in online["videos"]),
        "retained_positive_alerts": sum(
            alert["should_alert"] for video in online["videos"] for alert in video["alerts"]
        ),
        "suppressed_duplicate_alerts": sum(
            alert.get("suppressed_duplicate_of_event_id") is not None
            for video in online["videos"]
            for alert in video["alerts"]
        ),
        "positive_episode_groups_all": len(rows),
        "positive_episode_groups_official_scope": len(official_rows),
        "official_scope_videos_with_positive": len({row["video_id"] for row in official_rows}),
        "official_scope_endpoint_estimated": sum(
            row["endpoint_status"] == "estimated" for row in official_rows
        ),
        "official_scope_endpoint_unavailable": sum(
            row["endpoint_status"] != "estimated" for row in official_rows
        ),
        "official_scope_suppressed_duplicates": sum(
            row["suppressed_positive_count"] for row in official_rows
        ),
        "formal_event_metrics_ready": False,
        "blocking_human_fact": (
            "Map each official positive episode to the physical person/event and review the "
            "system endpoint without changing the frozen prediction."
        ),
    }
    summary_path = output_dir / "automatic-summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    review_data = {
        "online_sha256": source_hashes[str(args.online.resolve().relative_to(ROOT))],
        "proposal_sha256": source_hashes[str(args.proposal.resolve().relative_to(ROOT))],
        "rows": rows,
    }
    review_data_path = output_dir / "review-data.json"
    review_data_path.write_text(
        json.dumps(review_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    review_manifest = {
        "kind": "HASH_BOUND_EVENT_ACCEPTANCE_REVIEW",
        "status": "awaiting_human_event_review",
        "git_commit": git_commit(),
        "execution_fingerprint": online["execution_fingerprint"],
        "source_sha256": source_hashes,
        "automatic_summary_sha256": sha256(summary_path),
        "review_data_sha256": sha256(review_data_path),
        "required_official_episode_ids": [row["episode_id"] for row in official_rows],
        "counts": {
            "all_groups": len(rows),
            "official_groups": len(official_rows),
            "official_videos": len({row["video_id"] for row in official_rows}),
            "priority_groups_all": sum(row["priority"] for row in rows),
        },
    }
    review_manifest_path = output_dir / "review-manifest.json"
    review_manifest_path.write_text(
        json.dumps(review_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    page_data = {
        **review_data,
        "review_data_sha256": sha256(review_data_path),
        "review_manifest_sha256": sha256(review_manifest_path),
    }
    payload = json.dumps(page_data, ensure_ascii=False).replace("<", "\\u003c")
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>当前事件验收审核</title><style>body{font:16px/1.65 system-ui;margin:0;background:#eef3f7;color:#17324a}main{max-width:1160px;margin:auto;padding:20px}section,article{background:white;padding:18px;margin:14px 0;border-radius:11px;box-shadow:0 1px 4px #0001}video{width:100%;max-height:440px;background:#111}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:10px}.grid img{width:100%;height:210px;object-fit:contain;background:#e8edf1}button,select,input,textarea{font:inherit;padding:7px;margin:4px}textarea{width:96%;min-height:72px}.notice{background:#fff1c7;padding:13px;border-left:5px solid #d99c18}.status{font-weight:700}.meta{overflow-wrap:anywhere}.required{color:#a11}.controls{position:sticky;top:0;background:#eef3f7;padding:8px 0;z-index:2}</style><main><h1>当前事件与人物关联验收</h1><p class="notice">本页只绑定 2026-11-26 的 123 段新运行结果，不会修改已确认标签。正式评分范围有 21 个阳性事件组，默认只显示这些记录。请先看完整视频，再判断人物、实际动作关系和系统结束帧。无法确认时请选择“无法判断”，不要猜测。</p><div class="controls"><p>审核者：<input id="reviewer" placeholder="姓名或代号"> 视图：<select id="scope"><option value="official">正式76段中的阳性组</option><option value="risk">全部高风险组</option><option value="all">全部74组</option></select> <label><input id="pending" type="checkbox">只看未保存</label></p><p><button id="prev">上一组</button><select id="pick"></select><button id="next">下一组</button><button id="save">保存并下一组</button><button id="download">下载核对记录</button> <span class="status" id="saved"></span></p></div><div id="content"></div></main><script id="data" type="application/json">__DATA__</script><script id="app">
const bundle=JSON.parse(document.querySelector('#data').textContent),all=bundle.rows,key='event-acceptance-review-v2-'+bundle.online_sha256+'-'+bundle.review_manifest_sha256;let notes={};try{notes=JSON.parse(localStorage.getItem(key)||'{}')}catch(e){}const reviewer=document.querySelector('#reviewer');try{reviewer.value=localStorage.getItem(key+'-reviewer')||''}catch(e){}let view=[],index=0;const pick=document.querySelector('#pick'),content=document.querySelector('#content'),saved=document.querySelector('#saved');function selectRows(){const mode=document.querySelector('#scope').value,pending=document.querySelector('#pending').checked;return all.filter(r=>(mode==='official'?r.scoring_scope:mode==='risk'?r.priority:true)&&(!pending||!notes[r.episode_id]))}function progress(){const official=all.filter(r=>r.scoring_scope),done=official.filter(r=>notes[r.episode_id]).length;saved.textContent=`正式范围已保存 ${done}/${official.length}；全部已保存 ${Object.keys(notes).length}/${all.length}`}function refresh(keepId){view=selectRows();index=keepId?Math.max(0,view.findIndex(r=>r.episode_id===keepId)):Math.min(index,Math.max(0,view.length-1));if(index<0)index=0;pick.replaceChildren();view.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`视频${r.video_number} · ${r.video_id} · 轨迹${r.track_id} · ${r.episode_id.slice(0,8)}`;pick.append(o)});show()}function field(label,id,choices,old){const wrap=document.createElement('div'),l=document.createElement('label'),s=document.createElement('select');l.textContent=label+' * ';l.className='required';s.id=id;choices.forEach(([v,t])=>{const o=document.createElement('option');o.value=v;o.textContent=t;s.append(o)});s.value=old||'';wrap.append(l,s);return wrap}function show(){content.replaceChildren();progress();if(!view.length){content.textContent='当前筛选条件下没有待显示记录。若刚完成审核，可直接下载核对记录。';return}pick.value=index;const r=view[index],n=notes[r.episode_id]||{};const box=document.createElement('section'),h=document.createElement('h2');h.textContent=`视频 ${r.video_number} · ${r.video_id} · 轨迹 ${r.track_id}`;box.append(h);const info=document.createElement('p');info.className='meta';info.textContent=`事件组 ${r.episode_id}；首次阳性 ${r.first_positive_frame} 帧；系统终点 ${r.endpoint_frame_exclusive===null?'未估计':r.endpoint_frame_exclusive}；终点状态 ${r.endpoint_status}；保留阳性 ${r.retained_positive_count}；抑制重复 ${r.suppressed_positive_count}；同视频阳性轨迹 ${r.positive_track_count_in_video}`;box.append(info);const advice=document.createElement('p');advice.className='notice';advice.textContent=`AI建议（须看视频确认）：人物=${r.ai_suggestion.person}（${r.ai_suggestion.person_reason}）；动作=${r.ai_suggestion.episode}（${r.ai_suggestion.episode_reason}）；终点=${r.ai_suggestion.endpoint}（${r.ai_suggestion.endpoint_reason}）`;box.append(advice);const apply=document.createElement('button');apply.textContent='填入AI建议（仍需人工确认）';apply.onclick=()=>{document.querySelector('#person').value=r.ai_suggestion.person;document.querySelector('#episode').value=r.ai_suggestion.episode;document.querySelector('#physical').value=r.ai_suggestion.physical_event_label;document.querySelector('#endpoint').value=r.ai_suggestion.endpoint};box.append(apply);const v=document.createElement('video');v.controls=true;v.preload='metadata';v.src=r.video_url;box.append(v);const jump=document.createElement('button');jump.textContent='跳到首次阳性前约1秒';jump.onclick=()=>{v.currentTime=Math.max(0,r.first_positive_frame/r.fps-1)};box.append(jump);if(r.endpoint_frame_exclusive!==null){const end=document.createElement('button');end.textContent='跳到系统结束帧附近';end.onclick=()=>{v.currentTime=Math.max(0,r.endpoint_frame_exclusive/r.fps-1)};box.append(end)}r.members.forEach(m=>{const card=document.createElement('article'),h3=document.createElement('h3');h3.textContent=`${m.kind} · 起始 ${m.start_frame} 帧 · 语义 ${m.semantic_decision} · ${m.retained_alert?'保留告警':m.suppressed_duplicate?'重复已抑制':'未告警'}`;card.append(h3);const g=document.createElement('div');g.className='grid';m.views.forEach(x=>{const cell=document.createElement('div'),p=document.createElement('p'),img=document.createElement('img');p.textContent=`${x.role} · 第 ${x.frame} 帧`;img.src=x.url;img.alt=p.textContent;cell.append(p,img);g.append(cell)});card.append(g);box.append(card)});box.append(field('这组跟踪是否始终对应视频中的受试者 person-1？','person',[['','请选择'],['target','是，始终为受试者'],['other','不是，是其他人'],['switched','发生人物切换'],['uncertain','无法判断']],n.person));box.append(field('这些阳性候选与真实动作的关系？','episode',[['','请选择'],['one','同一次跌倒动作'],['multiple','包含不止一次跌倒'],['not_fall','不是跌倒，属于误报'],['uncertain','无法判断']],n.episode));const labelWrap=document.createElement('div'),label=document.createElement('label'),labelInput=document.createElement('input');label.textContent='实际事件代号 * ';label.className='required';labelInput.id='physical';labelInput.placeholder='如 fall-1；同视频同一动作填写相同代号';labelInput.value=n.physical_event_label||'';labelWrap.append(label,labelInput);box.append(labelWrap);box.append(field('系统估计终点与稳定阶段起点相比？','endpoint',[['','请选择'],['reasonable','大致对应（约±0.5秒）'],['early','偏早，动作仍在继续'],['late','偏晚，已稳定超过约0.5秒'],['unavailable','系统未估计出终点'],['uncertain','画面不足，无法判断']],n.endpoint));const t=document.createElement('textarea');t.id='note';t.placeholder='可选：记录遮挡、越界、人物切换或判断依据';t.value=n.note||'';box.append(t);content.append(box)}function save(){if(!view.length)return;const name=reviewer.value.trim();if(!name){saved.textContent='请先输入审核者';return}const r=view[index],record={video_id:r.video_id,video_number:r.video_number,episode_id:r.episode_id,track_id:r.track_id,reviewer:name,person:document.querySelector('#person').value,episode:document.querySelector('#episode').value,physical_event_label:document.querySelector('#physical').value.trim(),endpoint:document.querySelector('#endpoint').value,note:document.querySelector('#note').value,recorded_at:new Date().toISOString(),status:'human_review_note_not_imported'};if(!record.person||!record.episode||!record.physical_event_label||!record.endpoint){saved.textContent='四个必填项尚未完成';return}notes[r.episode_id]=record;try{localStorage.setItem(key,JSON.stringify(notes));localStorage.setItem(key+'-reviewer',name)}catch(e){saved.textContent='浏览器保存失败，请立即下载当前记录';return}if(document.querySelector('#pending').checked){refresh()}else{index=Math.min(index+1,view.length-1);show()}progress()}pick.onchange=()=>{index=Number(pick.value);show()};document.querySelector('#prev').onclick=()=>{index=Math.max(0,index-1);show()};document.querySelector('#next').onclick=()=>{index=Math.min(view.length-1,index+1);show()};document.querySelector('#scope').onchange=()=>{index=0;refresh()};document.querySelector('#pending').onchange=()=>{index=0;refresh()};document.querySelector('#save').onclick=save;document.querySelector('#download').onclick=()=>{const required=all.filter(r=>r.scoring_scope).map(r=>r.episode_id),missing=required.filter(id=>!notes[id]);const output={kind:'HASH_BOUND_EVENT_ACCEPTANCE_REVIEW_NOTES',status:missing.length?'partial':'official_scope_complete',source_online_sha256:bundle.online_sha256,source_proposal_sha256:bundle.proposal_sha256,source_review_data_sha256:bundle.review_data_sha256,source_review_manifest_sha256:bundle.review_manifest_sha256,missing_official_episode_ids:missing,records:Object.values(notes)};const url=URL.createObjectURL(new Blob([JSON.stringify(output,null,2)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='event-acceptance-review-notes-20261126.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);saved.textContent=missing.length?`已下载；正式范围还缺 ${missing.length} 组`:'已下载；正式范围记录完整'};refresh();
</script></html>"""
    run_day = datetime.fromtimestamp(args.online.stat().st_mtime).astimezone()
    html = html.replace("2026-11-26 的 123", f"{run_day:%Y-%m-%d} 的 123")
    html = html.replace(
        "event-acceptance-review-notes-20261126.json",
        f"event-acceptance-review-notes-{run_day:%Y%m%d}.json",
    )
    review_path = output_dir / "review.html"
    review_path.write_text(html.replace("__DATA__", payload), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "awaiting_human_event_review",
                "review": str(review_path),
                "all_groups": len(rows),
                "official_groups": len(official_rows),
                "official_videos": len({row["video_id"] for row in official_rows}),
                "priority_groups_all": sum(row["priority"] for row in rows),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
