"""Build private VFR browser replays from already recorded FallGuard cases.

Usage and evidence format are documented in README.md. Requires Python 3.10+,
FFmpeg and FFprobe. The input directory and generated media stay outside Git.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from fractions import Fraction
from hashlib import sha256
from itertools import pairwise
from math import ceil, floor
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def require(ok, what):
    if not ok:
        raise ValueError(what)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run(argv):
    cp = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True)
    if cp.returncode:
        # Keep private file names out of normal output.
        raise RuntimeError(f"{Path(argv[0]).name} exited with {cp.returncode}")
    return cp.stdout


def video_info(ffprobe, path):
    raw = run(
        [
            ffprobe,
            "-v",
            "error",
            "-threads",
            "2",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,time_base,nb_frames,duration_ts:"
            "frame=best_effort_timestamp,duration",
            "-of",
            "json",
            str(path),
        ]
    )
    v = json.loads(raw)
    stream = v["streams"][0]
    pts = [frame["best_effort_timestamp"] for frame in v["frames"]]
    require(
        len(pts) == int(stream["nb_frames"]) and all(left < right for left, right in pairwise(pts)),
        "Invalid frame count or timestamps",
    )
    tick = Fraction(stream["time_base"])
    return stream, pts, tick, int(v["frames"][-1]["duration"])


def make_privacy_filter(frames, width, height, *, block=5, extra=4):
    """A binary, moving mask covers the union of all nearby detections, with a safety margin."""
    masks = []
    for first in range(0, len(frames), block):
        last = min(len(frames) - 1, first + block - 1)
        boxes = [
            track["box"]
            for f in frames[max(0, first - extra) : last + extra + 1]
            for track in f["tracks"]
        ]
        if boxes:
            x1, y1, x2, y2 = zip(*boxes, strict=True)
            left = max(0, 8 * floor((min(x1) - 48) / 8))
            top = max(0, 8 * floor((min(y1) - 64) / 8))
            right = min(width, 8 * ceil((max(x2) + 48) / 8))
            bottom = min(height, 8 * ceil((max(y2) + 48) / 8))
        else:
            left, top, right, bottom = 0, 0, width, height
        for frame in frames[first : last + 1]:
            for t in frame["tracks"]:
                x, y, X, Y = t["box"]
                require(
                    left <= x < X <= right and top <= y < Y <= bottom,
                    "Mask does not cover observation",
                )
        masks.append(
            f"drawbox=x={left}:y={top}:w={right - left}:h={bottom - top}:"
            f"c=white:t=fill:enable='between(n,{first},{last})'"
        )
    return (
        "[0:v:0]setpts=PTS-STARTPTS,scale=iw:ih:in_range=auto:out_range=tv,format=yuv420p,split=3[room][person][mask];\n"
        f"[room]scale=448:252:flags=area,gblur=sigma=0.95,scale={width}:{height}:flags=bicubic,"
        "eq=saturation=0.83[bg];\n"
        f"[person]scale=48:27:flags=area,scale={width}:{height}:flags=neighbor,"
        "format=yuva420p[fg];\n"
        "[mask]format=gray,lut=y=0," + ",".join(masks) + ","
        "lut=y='if(gt(val,80),255,0)'[alpha];\n"
        "[fg][alpha]alphamerge[hidden];\n"
        "[bg][hidden]overlay=0:0:format=yuv420:shortest=1,setsar=1[out]"
    )


def transcode(ffmpeg, original, frames, width, height, dest):
    graph = make_privacy_filter(frames, width, height)
    args = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "2",
        "-i",
        str(original),
        "-filter_complex_threads",
        "3",
        "-filter_complex",
        graph,
        "-map",
        "[out]",
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-an",
        "-sn",
        "-dn",
        "-fps_mode",
        "passthrough",
        "-enc_time_base",
        "1:30000",
        "-video_track_timescale",
        "30000",
        "-c:v",
        "libx264",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        "-color_range",
        "tv",
        "-bf",
        "0",
        "-preset",
        "fast",
        "-crf",
        "24",
        "-g",
        "30",
        "-movflags",
        "+faststart",
        "-n",
        str(dest),
    ]
    run(args)


def poster(ffmpeg, video, frame_id, path):
    run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "2",
            "-i",
            str(video),
            "-an",
            "-map_metadata",
            "-1",
            "-vf",
            f"select=eq(n\\,{frame_id})",
            "-frames:v",
            "1",
            "-q:v",
            "2",
            "-n",
            str(path),
        ]
    )


def frames_for(trace, pts, tick):
    frames = [{"id": i, "t": float((p - pts[0]) * tick), "tracks": []} for i, p in enumerate(pts)]
    for obs in trace["trace"]:
        frame = frames[obs["f"]]
        require(abs(frame["t"] - obs["t"]) < 1e-8, "Observation time differs from frame PTS")
        frame["tracks"].append(
            dict(
                id=obs["id"],
                box=obs["xyxy"],
                label=obs["cls"],
                score=obs["conf"],
                state=obs["state"],
                ratio=obs["r"],
                velocity=obs["v"],
            )
        )
    return frames


def build_events(http, checked, frames):
    codes = {e["event_id"]: e["code"] for e in checked["events"]}
    alerts = {a["event_id"]: a for a in http["alerts"]}
    results = []
    for candidate, event in zip(checked["events"], http["events"], strict=True):
        eid = event["event_id"]
        require(eid == candidate["event_id"], "Unexpected candidate order")
        record = alerts[eid]
        decision = record["semantic_assessment"]
        semantic = decision["decision"]
        ok = decision["provider_success"] and decision["schema_valid"]
        duplicate = codes.get(record["suppressed_duplicate_of_event_id"])
        parent = codes.get(event["metadata"].get("parent_event_id"))
        phase = "error" if not ok else "duplicate" if duplicate else semantic
        require(
            phase in {"fall", "not_fall", "uncertain", "duplicate", "error"}, "Unexpected decision"
        )
        require(
            candidate["should_alert"] == record["should_alert"]
            and candidate.get("duplicate_of") == duplicate
            and candidate.get("parent") == parent
            and candidate["recorded_final"] == semantic,
            "Decision differs from replay audit",
        )
        start, end, ready = event["start_frame"], event["end_frame"], candidate["final_ready"]
        require(
            abs(frames[start]["t"] - event["start_time"]) < 1e-8
            and abs(frames[end]["t"] - event["end_time"]) < 1e-8,
            "Candidate timestamp mismatch",
        )
        reasons = {
            "duplicate": f"与 {duplicate} 属于同一过程，重复告警已抑制。",  # noqa: RUF001
            "error": "该次语义复核未取得有效结果。",
            "uncertain": "语义判定不确定，未触发告警。",  # noqa: RUF001
            "not_fall": "语义复核判定为未跌倒，未触发告警。",  # noqa: RUF001
            "fall": "语义复核判定为跌倒，应用保留告警决策。"  # noqa: RUF001
            if record["should_alert"]
            else "语义复核判定为跌倒，未触发告警。",  # noqa: RUF001
        }
        results.append(
            dict(
                id=codes[eid],
                eventId=eid,
                track=event["track_id"],
                startFrame=start,
                endFrame=end,
                startTime=frames[start]["t"],
                endTime=frames[end]["t"],
                readyFrame=ready,
                readyTime=frames[ready]["t"],
                phase=phase,
                semantic=semantic,
                alert=record["should_alert"],
                delivered=record["delivered"],
                confidence=decision["confidence"],
                decidedAt=record["decision_time_utc"],
                reason=reasons[phase],
                policyReasons=record["reasons"],
                modelReason=decision["reason"],
                parentId=parent,
                duplicateOf=duplicate,
                kind=candidate["kind"],
                status=event["status"],
                keyframes=candidate["core"],
                contextFrames=candidate["scene"],
                stableWindow=candidate.get("stable_start_mid_confirm", []),
            )
        )
    require(
        [codes[r["event_id"]] for r in http["alerts"]] == checked["review_order"],
        "Review order changed",
    )
    return results


def validate_video(ffprobe, path, original, metadata):
    src, t_src, unit_src, last = original
    dst, t_dst, unit_dst, tail = video_info(ffprobe, path)
    require(dst["codec_name"] == "h264" and dst["pix_fmt"] == "yuv420p", "Unexpected video format")
    require(dst["width"] == src["width"] and dst["height"] == src["height"], "Dimensions changed")
    require(t_dst[0] == 0 and len(t_src) == len(t_dst), "Frame count or start offset differs")
    for i, (p, q) in enumerate(zip(t_src, t_dst, strict=True)):
        require((p - t_src[0]) * unit_src == q * unit_dst, f"Output PTS mismatch at frame {i}")
        require(metadata["frames"][i]["t"] == float(q * unit_dst), "Replay time differs")
    require(
        last * unit_src == tail * unit_dst
        and float(dst["duration_ts"] * unit_dst) == metadata["duration"],
        "Duration differs",
    )
    streams = json.loads(
        run(
            [ffprobe, "-v", "error", "-show_entries", "stream=codec_type", "-of", "json", str(path)]
        )
    )
    require(streams["streams"] == [{"codec_type": "video"}], "Unexpected video attachment or audio")
    body = path.read_bytes()
    require(0 < body.find(b"moov") < body.find(b"mdat"), "moov missing before media data")


def one(args, name, manifest, summary):
    source = args.videos / (name + "01.mp4")
    root = args.evidence
    trace = read(root / "input" / (name + "-trace.json"))
    http = read(root / "input" / (name + "-http.json"))
    checked = summary[name]
    original = video_info(args.ffprobe, source)
    src, pts, tick, last = original
    require(tick == Fraction(1, 30000), "Unexpected time base")
    require((src["width"], src["height"]) == (1280, 720), "Unexpected video size")
    source_hash = digest(source)
    require(
        source_hash
        == trace["source"]["sha256"]
        == http["input_video"]["sha256"]
        == manifest["case"][name]["source_sha256"],
        "Source hashes differ",
    )
    require(
        len(pts) == http["frames"] == trace["source"]["frames"] == checked["input_frames"],
        "Frame count differs",
    )
    frames = frames_for(trace, pts, tick)
    events = build_events(http, checked, frames)
    poster_id = 117 if name == "fall" else 54
    info = dict(
        source_sha256=source_hash,
        width=src["width"],
        height=src["height"],
        duration=float((pts[-1] - pts[0] + last) * tick),
        frames=frames,
        events=events,
        timeBase=str(tick),
        sourceFirstPts=pts[0],
        sourceVideo=trace["source"]["video_id"],
        posterFrame=poster_id,
        posterTime=frames[poster_id]["t"],
        reviewOrder=checked["review_order"],
        model="RF-DETR Small + Qwen3.5-4B",
        mode="recorded_replay",
        readyBasis="last_required_input_frame",
        timedSource="normalized_video_pts",
        privacy="downsampled_room_and_masked_body",
        traceCommit=manifest["trace_source_commit"],
        reportCommit=manifest["http_source_commit"],
    )
    target = args.output / name
    files = ["video.mp4", "poster.jpg", "replay.json"]
    if not args.verify:
        target.mkdir(parents=True, exist_ok=True)
        require(not any((target / f).exists() for f in files), "Choose an empty output directory")
        with TemporaryDirectory(prefix=".private-", dir=target) as local:
            tmp = Path(local)
            transcode(args.ffmpeg, source, frames, src["width"], src["height"], tmp / "video.mp4")
            validate_video(args.ffprobe, tmp / "video.mp4", original, info)
            poster(args.ffmpeg, tmp / "video.mp4", poster_id, tmp / "poster.jpg")
            info.update(
                video_sha256=digest(tmp / "video.mp4"), poster_sha256=digest(tmp / "poster.jpg")
            )
            save(tmp / "replay.json", info)
            for f in files:
                require(not (target / f).exists(), "Target already exists")
                (tmp / f).rename(target / f)
    else:
        validate_video(args.ffprobe, target / "video.mp4", original, info)
    info.update(
        video_sha256=digest(target / "video.mp4"), poster_sha256=digest(target / "poster.jpg")
    )
    require(read(target / "replay.json") == info, "Metadata mismatch")
    require(source_hash == digest(source), "Original changed")
    print(
        name,
        "PASS",
        "frames",
        len(pts),
        "duration",
        info["duration"],
        "PTS error 0",
        "bytes",
        {f: (target / f).stat().st_size for f in files},
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--videos", type=Path, required=True, help="folder with fall01.mp4 and adl01.mp4"
    )
    parser.add_argument("--evidence", type=Path, required=True, help="case audit folder")
    parser.add_argument("--output", type=Path, required=True, help="private output folder")
    parser.add_argument("--ffmpeg", default=which("ffmpeg"))
    parser.add_argument("--ffprobe", default=which("ffprobe"))
    parser.add_argument(
        "--verify", action="store_true", help="verify an existing build without modification"
    )
    args = parser.parse_args()
    require(args.ffmpeg and args.ffprobe, "FFmpeg and FFprobe are required")
    manifest = read(args.evidence / "manifest.json")
    for f, h in manifest["input_sha256"].items():
        require(digest(args.evidence / "input" / f) == h, "Audit input hash mismatch")
    summary = read(args.evidence / "output" / "audit.json")
    for name in ("fall", "adl"):
        one(args, name, manifest, summary)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, KeyError, OSError) as exc:
        raise SystemExit(
            "FAIL: " + (type(exc).__name__ if isinstance(exc, OSError) else str(exc))
        ) from None
