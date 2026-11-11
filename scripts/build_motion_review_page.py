#!/usr/bin/env python3
# ruff: noqa: E501,RUF001
"""Build a read-only local viewer for integrated motion-recheck images."""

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
    parser.add_argument("--online-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    run = json.loads(args.online_report.read_text(encoding="utf-8"))
    if run["status"] != "passed":
        raise ValueError("Only a complete successful run may be displayed")
    source_path = ROOT / "data/processed/gmdcsa24/manifest.json"
    if sha(source_path) != run["manifest_sha256"]:
        raise ValueError("Source manifest differs from the online run")
    manifest = {
        v["video_id"]: v for v in json.loads(source_path.read_text(encoding="utf-8"))["records"]
    }
    annotations = ROOT / "artifacts/ai-assistance/20261017/development-snapshot/video_reviews.jsonl"
    order = {
        v["video_id"]: i
        for i, v in enumerate(
            (json.loads(s) for s in annotations.read_text(encoding="utf-8").splitlines()), 1
        )
    }
    dataset = (
        ROOT
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
    )
    rows = []
    for video in run["videos"]:
        vid = video["video_id"]
        source = (dataset / manifest[vid]["relative_path"]).resolve()
        if not source.is_relative_to(dataset.resolve()) or sha(source) != manifest[vid]["sha256"]:
            raise ValueError(f"Source video changed: {vid}")
        alerts = {a["event_id"]: a for a in video["alerts"]}
        for index, event in enumerate(video["rechecks"], 1):
            views = []
            for frame in event["keyframes"]:
                ref = frame["person_crop"] or frame["full_frame"]
                image = Path(ref["path"]).resolve()
                if sha(image) != ref["sha256"]:
                    raise ValueError(f"Image hash changed: {image}")
                views.append(
                    {"role": frame["role"], "frame": frame["frame_id"], "url": image.as_uri()}
                )
            metadata = event.get("metadata", {})
            if metadata.get("five_view_status") == "verified":
                context_views = []
                for role in ("before", "after"):
                    image = Path(metadata[f"five_view_{role}_path"]).resolve()
                    if sha(image) != metadata[f"five_view_{role}_sha256"]:
                        raise ValueError(f"Context image hash changed: {image}")
                    context_views.append(
                        {
                            "role": f"场景{role}",
                            "frame": image.stem.split("-")[-1],
                            "url": image.as_uri(),
                        }
                    )
                views = [context_views[0], *views, context_views[1]]
            alert = alerts[event["event_id"]]
            assessment = alert.get("semantic_assessment")
            rows.append(
                {
                    "video_id": vid,
                    "video_number": order[vid],
                    "candidate": index,
                    "video_url": source.as_uri(),
                    "views": views,
                    "decision": assessment["decision"] if assessment else None,
                    "reason": assessment["reason"] if assessment else "语义复核不可用",
                    "alert": alert["should_alert"],
                }
            )
    payload = json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>新取帧结果查看</title><style>body{font:16px/1.6 system-ui;background:#f4f7fa;color:#172c3b;margin:0}header{background:#123346;color:white;padding:20px}main{max-width:1100px;margin:auto;padding:20px}select,button{font:inherit;padding:8px}section{background:white;padding:18px;margin:16px 0;border-radius:10px}video{width:100%;max-height:420px;background:#111}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}.grid img{width:100%;height:270px;object-fit:contain;background:#e9eef2}.note{background:#fff3d6;padding:12px}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>
<header><h1>新取帧结果查看</h1></header><main><p class="note">这是开发集实验结果；图片由程序自动选取，五帧复核成功时一并显示两张场景图。模型判断仍需结合完整视频判断。页面只供查看，不修改原审核笔记或标签。</p><p><button id="prev">上一条</button> <select id="pick"></select> <button id="next">下一条</button></p><div id="content"></div></main>
<script id="data" type="application/json">__DATA__</script><script>
const data=JSON.parse(document.getElementById('data').textContent);const pick=document.getElementById('pick'),content=document.getElementById('content');let i=0;
data.forEach((r,n)=>{let o=document.createElement('option');o.value=n;o.textContent=`视频${r.video_number} · ${r.video_id} · 新候选${r.candidate}`;pick.append(o)});
function show(){content.replaceChildren();if(!data.length){content.textContent='没有新增候选';return}pick.value=i;let r=data[i],s=document.createElement('section');content.append(s);let h=document.createElement('h2');h.textContent=`视频 ${r.video_number} · ${r.video_id} · 新候选 ${r.candidate}`;s.append(h);let v=document.createElement('video');v.controls=true;v.preload='metadata';v.src=r.video_url;s.append(v);let g=document.createElement('div');g.className='grid';s.append(g);r.views.forEach(x=>{let cell=document.createElement('div'),p=document.createElement('p'),im=document.createElement('img');p.textContent=`${x.role} · 第 ${x.frame} 帧`;im.src=x.url;im.alt=p.textContent;cell.append(p,im);g.append(cell)});let d=document.createElement('details'),sum=document.createElement('summary'),pre=document.createElement('pre');sum.textContent='查看 Qwen 判断';pre.textContent=`结果：${r.decision||'不可用'}；告警：${r.alert?'是':'否'}\\n${r.reason}`;d.append(sum,pre);s.append(d)}
pick.onchange=()=>{i=Number(pick.value);show()};document.getElementById('prev').onclick=()=>{i=Math.max(0,i-1);show()};document.getElementById('next').onclick=()=>{i=Math.min(data.length-1,i+1);show()};show();</script></html>"""
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html.replace("__DATA__", payload), encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "candidate_count": len(rows)}))


if __name__ == "__main__":
    main()
