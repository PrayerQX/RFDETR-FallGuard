#!/usr/bin/env python3
# ruff: noqa: E501,RUF001
"""Build a local, non-mutating evidence viewer for tracked alert episodes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    online_path = ROOT / "artifacts/acceptance-20261028/context-online-all/online-report.json"
    diag_path = ROOT / "artifacts/endpoint-dedup-20261118/endpoint-diagnostic-current.json"
    dedup_path = ROOT / "artifacts/endpoint-dedup-20261118/historical-dedup-replay.json"
    manifest_path = ROOT / "data/processed/gmdcsa24/manifest.json"
    labels_path = ROOT / "artifacts/ai-assistance/20261017/development-snapshot/video_reviews.jsonl"
    online, diag, dedup, manifest = [
        json.loads(x.read_text(encoding="utf8"))
        for x in (online_path, diag_path, dedup_path, manifest_path)
    ]
    if (
        online["status"] != "passed"
        or dedup["status"] != "passed"
        or sha(online_path) != dedup["source_sha256"]
        or sha(online_path) != diag["source_sha256"][str(online_path.relative_to(ROOT))]
        or sha(manifest_path) != online["manifest_sha256"]
    ):
        raise ValueError("Input provenance mismatch")
    labels = [
        json.loads(s) for s in labels_path.read_text(encoding="utf8").splitlines() if s.strip()
    ]
    order = {v["video_id"]: i for i, v in enumerate(labels, 1)}
    records = {v["video_id"]: v for v in manifest["records"] if v["subject_id"] in (1, 2, 3)}
    if (
        len(order) != 123
        or set(order) != set(records)
        or set(order) != {v["video_id"] for v in online["videos"]}
    ):
        raise ValueError("Only complete S1-S3 records are supported")
    video_records = {v["video_id"]: v for v in online["videos"]}
    duplicate_counts: dict[str, int] = {}
    for d in dedup["suppressed"]:
        duplicate_counts[d["episode_id"]] = duplicate_counts.get(d["episode_id"], 0) + 1
    dataset = (
        ROOT
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
    ).resolve()
    rows = []
    for item in diag["rows"]:
        if not item["episodes"]:
            continue
        vid = item["video_id"]
        source = (dataset / records[vid]["relative_path"]).resolve()
        if not source.is_relative_to(dataset) or sha(source) != records[vid]["sha256"]:
            raise ValueError(f"Video mismatch: {vid}")
        video = video_records[vid]
        events = {e["event_id"]: e for e in video["events"]}
        alerts = {a["event_id"]: a for a in video["alerts"]}
        tracks = {e["track_id"] for e in item["episodes"]}
        for episode in item["episodes"]:
            parent_id = episode["episode_id"]
            parent = events[parent_id]
            members = [
                e
                for e in video["events"]
                if e["event_id"] == parent_id or e["metadata"].get("parent_event_id") == parent_id
            ]
            pictures = []
            for event in sorted(members, key=lambda x: (x["start_frame"], x["event_id"])):
                if any(event[k] != parent[k] for k in ("source_id", "session_id", "track_id")):
                    raise ValueError("Parent-child track scope differs")
                views = []
                meta = event["metadata"]
                if meta.get("five_view_status") == "verified":
                    path = Path(meta["five_view_before_path"]).resolve()
                    if sha(path) != meta["five_view_before_sha256"]:
                        raise ValueError("Before context hash changed")
                    views.append(
                        {
                            "role": "前场景",
                            "frame": path.stem.rsplit("-", 1)[-1],
                            "url": path.as_uri(),
                        }
                    )
                for frame in event["keyframes"]:
                    ref = frame.get("person_crop") or frame.get("full_frame")
                    if not ref:
                        continue
                    path = Path(ref["path"]).resolve()
                    if sha(path) != ref["sha256"]:
                        raise ValueError("Keyframe hash changed")
                    views.append(
                        {"role": frame["role"], "frame": frame["frame_id"], "url": path.as_uri()}
                    )
                if meta.get("five_view_status") == "verified":
                    path = Path(meta["five_view_after_path"]).resolve()
                    if sha(path) != meta["five_view_after_sha256"]:
                        raise ValueError("After context hash changed")
                    views.append(
                        {
                            "role": "后场景",
                            "frame": path.stem.rsplit("-", 1)[-1],
                            "url": path.as_uri(),
                        }
                    )
                alert = alerts.get(event["event_id"]) or {}
                pictures.append(
                    {
                        "event_id": event["event_id"],
                        "start_frame": event["start_frame"],
                        "kind": meta.get("candidate_kind", "original"),
                        "historical_alert": alert.get("should_alert", False),
                        "views": views,
                    }
                )
            duplicate_count = duplicate_counts.get(parent_id, 0)
            priority = episode["status"] != "estimated" or duplicate_count > 0 or len(tracks) > 1
            rows.append(
                {
                    "video_id": vid,
                    "video_number": order[vid],
                    "video_url": source.as_uri(),
                    "fps": records[vid]["fps"],
                    "episode_id": parent_id,
                    "track_id": episode["track_id"],
                    "first_alert_frame": episode["start_frame"],
                    "parent_start_frame": episode["parent_start_frame"],
                    "end_frame": episode["estimated_end_frame_exclusive"],
                    "end_status": episode["status"],
                    "duplicate_count": duplicate_count,
                    "track_count_in_video": len(tracks),
                    "priority": priority,
                    "members": pictures,
                }
            )
    if len(rows) != 74:
        raise ValueError(f"Expected 74 historical alert groups; got {len(rows)}")
    payload = json.dumps(
        {
            "source_online_sha256": sha(online_path),
            "source_diagnostic_sha256": sha(diag_path),
            "source_labels_sha256": sha(labels_path),
            "rows": rows,
        },
        ensure_ascii=False,
    ).replace("<", "\\u003c")
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>事件与人物关联核对</title><style>body{font:16px/1.6 system-ui;margin:0;background:#f3f7fa;color:#153148}main{max-width:1100px;margin:auto;padding:20px}section,article{background:#fff;padding:18px;margin:14px 0;border-radius:10px}video{width:100%;max-height:390px;background:#111}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:8px}img{width:100%;height:190px;object-fit:contain;background:#ebeff2}button,select,input,textarea{font:inherit;padding:7px;margin:3px}textarea{width:95%;min-height:80px}.note{background:#fff3d6;padding:12px}.meta{overflow-wrap:anywhere}</style><main><h1>事件与人物关联核对</h1><p class="note">只检查模型候选属于谁、是否同一次动作，以及估计终点是否可见；不会修改你已确认的人工标签。模型历史告警仅供定位。无法判断时选择“无法判断”。记录保存在当前浏览器，请最后下载备份。跳转时间按平均帧率近似，准确边界以原始帧为准。</p><p>审核者：<input id="reviewer" placeholder="输入姓名或代号"> <button id="download">下载核对记录</button> <span id="saved"></span></p><p><label><input id="priority" type="checkbox" checked>只看优先核查（未知终点、同组重复或同视频多轨迹）</label></p><p><button id="prev">上一组</button><select id="pick"></select><button id="next">下一组</button><button id="save">保存当前记录</button></p><div id="content"></div></main><script id="data" type="application/json">__DATA__</script><script>
const bundle=JSON.parse(document.querySelector('#data').textContent),all=bundle.rows,key='episode-review-v1-'+bundle.source_online_sha256+'-'+bundle.source_diagnostic_sha256;let notes={};try{notes=JSON.parse(localStorage.getItem(key)||'{}')}catch(e){}let view=[],index=0;const pick=document.querySelector('#pick'),content=document.querySelector('#content'),saved=document.querySelector('#saved'),reviewer=document.querySelector('#reviewer');function refresh(){view=all.filter(r=>!document.querySelector('#priority').checked||r.priority);index=Math.min(index,Math.max(0,view.length-1));pick.replaceChildren();view.forEach((r,i)=>{let o=document.createElement('option');o.value=i;o.textContent=`视频${r.video_number} · ${r.video_id} · 轨迹${r.track_id} · ${r.episode_id.slice(0,8)}`;pick.append(o)});show()}function field(label,id,choices,old){let wrap=document.createElement('div'),l=document.createElement('label'),s=document.createElement('select');l.textContent=label;s.id=id;choices.forEach(([v,t])=>{let o=document.createElement('option');o.value=v;o.textContent=t;s.append(o)});s.value=old||'';wrap.append(l,s);return wrap}function show(){content.replaceChildren();saved.textContent=`已保存 ${Object.keys(notes).length} 组`;if(!view.length){content.textContent='没有符合筛选条件的事件组';return}pick.value=index;const r=view[index],n=notes[r.episode_id]||{};let box=document.createElement('section'),h=document.createElement('h2');h.textContent=`视频 ${r.video_number} · ${r.video_id} · 轨迹 ${r.track_id}`;box.append(h);let info=document.createElement('p');info.className='meta';info.textContent=`父事件 ${r.episode_id}；首次阳性候选起点 ${r.first_alert_frame} 帧；估计终点 ${r.end_frame===null?'未知':r.end_frame}；状态 ${r.end_status}；历史同组重复 ${r.duplicate_count}；视频内阳性轨迹数 ${r.track_count_in_video}`;box.append(info);let v=document.createElement('video');v.id='video';v.controls=true;v.preload='metadata';v.src=r.video_url;box.append(v);let jump=document.createElement('button');jump.textContent='跳到首次阳性候选附近（约）';jump.onclick=()=>{v.currentTime=Math.max(0,r.first_alert_frame/r.fps-1)};box.append(jump);r.members.forEach(m=>{let card=document.createElement('article'),h3=document.createElement('h3');h3.textContent=`${m.kind} · 起始帧 ${m.start_frame} · 历史阳性 ${m.historical_alert?'是':'否'} · ${m.event_id.slice(0,8)}`;card.append(h3);let g=document.createElement('div');g.className='grid';m.views.forEach(x=>{let cell=document.createElement('div'),p=document.createElement('p'),img=document.createElement('img');p.textContent=`${x.role} · 第 ${x.frame} 帧`;img.src=x.url;img.alt=p.textContent;cell.append(p,img);g.append(cell)});card.append(g);box.append(card)});box.append(field('这一组图片是否为同一人？','person',[['','请选择'],['same','同一人'],['different','不是同一人'],['uncertain','无法判断']],n.person));box.append(field('这些阳性候选是否属于同一次动作？','episode',[['','请选择'],['one','同一次'],['multiple','不止一次'],['uncertain','无法判断']],n.episode));box.append(field('系统估计终点与视频中的稳定起始相比？','endpoint',[['','请选择'],['reasonable','大致对应'],['early','偏早'],['late','偏晚'],['uncertain','无法判断或未估计']],n.endpoint));let t=document.createElement('textarea');t.id='note';t.placeholder='可选：记录依据、遮挡或疑问';t.value=n.note||'';box.append(t);content.append(box)}function save(){if(!view.length)return;let name=reviewer.value.trim();if(!name){saved.textContent='请先输入审核者';return}let r=view[index],record={video_id:r.video_id,video_number:r.video_number,episode_id:r.episode_id,reviewer:name,person:document.querySelector('#person').value,episode:document.querySelector('#episode').value,endpoint:document.querySelector('#endpoint').value,note:document.querySelector('#note').value,recorded_at:new Date().toISOString(),status:'human_review_note_not_imported'};if(!record.person&&!record.episode&&!record.endpoint&&!record.note.trim()){saved.textContent='请选择至少一项或填写备注';return}notes[r.episode_id]=record;try{localStorage.setItem(key,JSON.stringify(notes));saved.textContent=`已保存 ${Object.keys(notes).length} 组`}catch(e){saved.textContent='浏览器保存失败，请勿关闭页面'}}pick.onchange=()=>{index=Number(pick.value);show()};document.querySelector('#prev').onclick=()=>{index=Math.max(0,index-1);show()};document.querySelector('#next').onclick=()=>{index=Math.min(view.length-1,index+1);show()};document.querySelector('#priority').onchange=()=>{index=0;refresh()};document.querySelector('#save').onclick=save;document.querySelector('#download').onclick=()=>{let output={kind:'EPISODE_REVIEW_NOTES_NOT_IMPORTED',source_online_sha256:bundle.source_online_sha256,source_diagnostic_sha256:bundle.source_diagnostic_sha256,source_labels_sha256:bundle.source_labels_sha256,records:Object.values(notes)};let url=URL.createObjectURL(new Blob([JSON.stringify(output,null,2)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='episode-review-notes.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};refresh();</script></html>"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html.replace("__DATA__", payload), encoding="utf8")
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "groups": len(rows),
                "priority_groups": sum(r["priority"] for r in rows),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
