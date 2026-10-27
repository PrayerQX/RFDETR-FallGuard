# Temporal Design

## Coordinates and units

- Image x increases rightward and image y increases downward.
- A positive `center_dy_pixels` is downward motion.
- Aspect ratio is always `bbox_width / bbox_height`.
- Displacement is stored in pixels and normalized by frame width, frame height, and previous
  person height.
- Speed is displacement divided by `timestamp_seconds` difference. It is never implicitly
  "pixels per frame".
- Non-increasing timestamps raise `NonMonotonicTimestampError`. Video reading may use
  `frame_id / FPS` only when the container timestamp is unusable and valid FPS exists.

For consecutive observations `p` and `c`:

```text
dt = c.timestamp_seconds - p.timestamp_seconds
dy_pixels = c.center_y - p.center_y
dy_frame_height = dy_pixels / c.frame_height
vertical_speed_frame_height_per_second = dy_frame_height / dt
aspect_ratio_width_over_height = c.width / c.height
```

## Smoothing and missing observations

The extractor stores at most `smoothing_window` recent feature records for each scoped track and
uses a simple arithmetic mean for geometric signals. Raw posture class and confidence remain the
current observation; a majority-vote class is not silently invented.

Short occlusion is handled by ByteTrack's `lost_track_buffer`. The local `TrackManager` retains a
bounded observation history. If a candidate track remains missing longer than
`track_timeout_seconds`, the state machine emits a `RESOLVED` transition whose reason contains
the observed timeout. A new source/session must reset ByteTrack.

## State transitions

```text
UPRIGHT -> SUSPECTED
  downward-speed or configured falling class
  (ratio and configured lying class are support evidence, not event initiators)

SUSPECTED -> FALLING
  evidence persists for suspect_duration_seconds

SUSPECTED -> UPRIGHT
  upright class plus upright aspect ratio and no fall signal

FALLING -> LYING
  configured lying class or falling duration reaches lying_duration_seconds

LYING -> RECOVERING
  upright class plus upright aspect ratio

RECOVERING -> RESOLVED
  upright evidence persists for suspect_duration_seconds

RECOVERING -> FALLING
  fall evidence returns
```

Every actual change produces `TransitionRecord.reason`. Floating-duration comparisons use a
`1e-9` numerical tolerance so an exact configured boundary is not delayed by binary rounding.
`SUSPECTED` is an internal candidate and does not create a `FallEvent`; the event is promoted
only when persistent evidence reaches `FALLING` (or a direct `LYING` confirmation). This keeps
ordinary static lying and a single wide bounding box from becoming completed fall events.

## Profiles

`configs/profiles/development.yaml` values are provisional and exist for unit tests and UI
integration. They must not be reported as validated thresholds. The experiment profile keeps
all thresholds null, so the state machine and formal benchmark fail before execution. Source
code does not fill those null values.

## Online keyframes

The offline candidate builder replays validated detector caches through the same ByteTrack,
temporal pipeline and bounded frame selector as online processing. It checks source video hashes,
cache frame counts, timestamps, dimensions and source IDs before assigning a new replay session.
Missing roles remain absent. Online and persisted-candidate semantic requests use the same
context, listing actual image roles/times and missing views without exposing weak clip labels.
Persisted image hashes and strict chronological order are checked before model inference.

The frame ring stores bounding boxes and motion scores for each `(source_id, session_id,
track_id)`. Selection uses only frames from the event's source/session in which that exact
track was observed. A different person's bounding box or motion peak never substitutes for
missing evidence, including when full-frame retention is enabled.

The anchor is `lying_started_at_seconds` when present, otherwise the event end or start time.
It cannot precede the event start. The three selection windows are disjoint:

- `before`: strictly before the event start, nearest to start minus `before_offset_seconds`.
- `during`: from the event start through the anchor, taking the event person's maximum motion
  score; equal scores prefer the frame nearest the anchor.
- `after`: strictly after the anchor, nearest to anchor plus `after_offset_seconds`.

Available selections are returned in role order with strictly increasing timestamps. Video
boundaries, occlusion, and ring eviction can leave a role unavailable; it is omitted rather
than filled by a duplicate or a frame from another time window. Semantic context declares the
actual image roles and missing roles, and asks for `uncertain` when the available views are
insufficient. With no retained event-person images, the pipeline skips the provider call and
uses the existing alert policy for unavailable semantic evidence.

These rules govern the online pipeline. Previously generated offline candidate bundles and
their historical semantic results are not rewritten by a source change.

## End of a finite video

Call `FallGuardPipeline.finish()` after the last decoded frame. Confirmed active events close
as `truncated` using that observed frame ID and video timestamp, with `right_censored=true` and
`closure_reason=end_of_video`. No recovery transition or future frame is invented. Internal
unconfirmed candidates are discarded. Unreviewed confirmed events receive a final semantic
attempt with the available images; already reviewed events are not evaluated twice. A finished
pipeline rejects further frames, and each additional clip requires a fresh pipeline instance.
