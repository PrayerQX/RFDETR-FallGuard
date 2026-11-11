#!/usr/bin/env python3
# ruff: noqa: E501,RUF001
"""Create a read-only viewer for actual four/five-image context confirmations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_image(path_value: str, digest: str, label: str) -> dict[str, str]:
    path = Path(path_value).resolve()
    if sha(path) != digest:
        raise ValueError("Context image changed")
    return {"url": path.as_uri(), "label": label}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--online-report", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    run = json.loads(a.online_report.read_text(encoding="utf8"))
    manifest_path = ROOT / "data/processed/gmdcsa24/manifest.json"
    if run["status"] != "passed" or run["manifest_sha256"] != sha(manifest_path):
        raise ValueError("Run failed or source manifest changed")
    manifest = {
        x["video_id"]: x
        for x in json.loads(manifest_path.read_text(encoding="utf8"))["records"]
        if x["subject_id"] in (1, 2, 3)
    }
    review_file = ROOT / "artifacts/ai-assistance/20261017/development-snapshot/video_reviews.jsonl"
    order = {
        x["video_id"]: i
        for i, x in enumerate(
            (json.loads(s) for s in review_file.read_text(encoding="utf8").splitlines()), 1
        )
    }
    dataset = (
        ROOT
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
    ).resolve()
    rows = []
    for video in run["videos"]:
        vid = video["video_id"]
        source = (dataset / manifest[vid]["relative_path"]).resolve()
        if not source.is_relative_to(dataset) or sha(source) != manifest[vid]["sha256"]:
            raise ValueError(f"Video changed: {vid}")
        alerts = {x["event_id"]: x for x in video["alerts"]}
        for event in video["events"]:
            meta = event["metadata"]
            if meta.get("five_view_status") != "verified":
                continue
            if event["event_id"] not in alerts:
                raise ValueError("Verified event has no recorded decision")
            images = []

            images.append(
                checked_image(
                    meta["five_view_before_path"], meta["five_view_before_sha256"], "前场景"
                )
            )
            for view in sorted(event["keyframes"], key=lambda x: x["timestamp_seconds"]):
                ref = view["person_crop"] or view["full_frame"]
                if ref:
                    images.append(
                        checked_image(
                            ref["path"], ref["sha256"], f"{view['role']} · 第 {view['frame_id']} 帧"
                        )
                    )
            images.append(
                checked_image(
                    meta["five_view_after_path"], meta["five_view_after_sha256"], "后场景"
                )
            )
            if len(images) != meta["context_view_count"]:
                raise ValueError("Displayed images differ from reviewed context count")
            alert = alerts[event["event_id"]]
            assessment = alert.get("semantic_assessment") or {}
            rows.append(
                {
                    "video_id": vid,
                    "video_number": order[vid],
                    "video_url": source.as_uri(),
                    "images": images,
                    "alert": alert["should_alert"],
                    "decision": assessment.get("decision"),
                    "reason": assessment.get("reason"),
                    "event_id": event["event_id"],
                }
            )
    payload = json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>上下文复核实测</title><style>body{font:16px/1.6 system-ui;margin:0;background:#f4f7fa;color:#173142}main{max-width:1100px;margin:auto;padding:20px}section{background:white;padding:20px;border-radius:10px}video{width:100%;max-height:400px;background:#111}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}img{width:100%;height:220px;object-fit:contain;background:#edf1f4}button,select{font:inherit;padding:8px}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><main><h1>上下文复核实测</h1><p>按模型实际输入顺序显示真实图片；结果来自开发集实验，须结合原视频判断。页面不修改标签。</p><button id="prev">上一条</button> <select id="pick"></select> <button id="next">下一条</button><section id="content"></section></main><script id="data" type="application/json">__DATA__</script><script>
const rows=JSON.parse(document.querySelector('#data').textContent),pick=document.querySelector('#pick'),content=document.querySelector('#content');let index=0;rows.forEach((r,i)=>{let o=document.createElement('option');o.value=i;o.textContent=`视频 ${r.video_number} · ${r.video_id} · ${r.images.length} 图 · ${r.event_id.slice(0,8)}`;pick.append(o)});function show(){content.replaceChildren();if(!rows.length){content.textContent='没有成功复核的候选';return}pick.value=index;let r=rows[index],h=document.createElement('h2');h.textContent=`视频 ${r.video_number} · ${r.video_id}`;content.append(h);let v=document.createElement('video');v.controls=true;v.preload='metadata';v.src=r.video_url;content.append(v);let grid=document.createElement('div');grid.className='grid';content.append(grid);r.images.forEach(x=>{let d=document.createElement('div'),p=document.createElement('p'),img=document.createElement('img');p.textContent=x.label;img.src=x.url;img.alt=x.label;d.append(p,img);grid.append(d)});let pre=document.createElement('pre');pre.textContent=`结果：${r.decision}；告警：${r.alert?'是':'否'}\\n${r.reason||''}`;content.append(pre)}pick.onchange=()=>{index=Number(pick.value);show()};document.querySelector('#prev').onclick=()=>{index=Math.max(0,index-1);show()};document.querySelector('#next').onclick=()=>{index=Math.min(rows.length-1,index+1);show()};show();</script></html>"""
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(html.replace("__DATA__", payload), encoding="utf8")
    print(
        json.dumps({"output": str(a.output.resolve()), "candidates": len(rows)}, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
