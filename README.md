# CrowdSafe — Computer Vision Module

CrowdSafe is a hackathon project for crowd safety awareness. This repository branch implements the **computer vision module only**: person detection, multi-object tracking, per-frame counting, tracking analytics, and a relative crowd occupancy metric.

This module does **not** include simulation, frontend UI, or a production backend API. It exposes a clean Python interface (`process_frame` / `process_video`) so a future CrowdSafe backend / live-monitoring consumer can use structured JSON results.

## What this module does

1. **Person detection** — YOLO (Ultralytics), **person class only**
2. **Multi-object tracking** — ByteTrack (default) or IoU tracker, with **persistent track IDs**
3. **Per-frame person count** — number of active tracks
4. **Crowd density / occupancy** — configurable **relative** occupancy proxy (not calibrated people/m²)
5. **Tracking analytics** — session metrics (unique IDs, max/avg count, entries/exits, smoothed trend, per-track speed/direction)
6. **Zone-based crowd analysis** — configurable regions with per-zone count, relative occupancy, speed, direction
7. **Structured output** — JSON-serializable frame results for later API integration
8. **Visual debug overlay** — boxes, IDs, confidence, count, occupancy for demos

## Architecture

```
Video / Webcam
      ↓
Frame acquisition (OpenCV)
      ↓
Person detection (YOLO)          ─┐
      ↓                            ├─ or ByteTrack end-to-end track()
Multi-object tracking              ─┘
      ↓
Persistent track IDs
      ↓
CrowdAnalyzer (count + density + occupancy status)
      ↓
TrackingAnalytics (session stats, entries/exits, trend)
      ↓
FrameResult (+ analytics) → JSON / JSONL
```

| Path | Role |
|------|------|
| `cv/config.py` | Model, thresholds, tracker, density, analytics, I/O settings |
| `cv/detector.py` | Replaceable person detector (`YOLOPersonDetector`) |
| `cv/tracker.py` | `ByteTrackTracker` / `IoUTracker` |
| `cv/crowd_analyzer.py` | Count, density, occupancy status |
| `cv/tracking_analytics.py` | Session analytics (entries/exits, trend, track metadata, motion) |
| `cv/zones.py` | Configurable zones + per-zone crowd aggregates |
| `cv/schemas.py` | `Detection`, `TrackResult`, `FrameResult` |
| `cv/pipeline.py` | `CrowdSafePipeline.process_frame` / `process_video` |
| `cv/visualization.py` | Display-only overlay (independent of analytics) |
| `scripts/run_detection.py` | Detection-only demo |
| `scripts/run_tracking.py` | Full detect + track + analytics demo |
| `tests/` | Format, ID stability, density, analytics tests (no camera) |
| `data/input/` | Place sample videos here |
| `data/output/` | JSONL / summary / analytics / annotated video |

## Installation

Use the project virtualenv (Python **3.13** in `.venv`). System Python 3.14 is not required.

```powershell
# From repo root
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On first YOLO run, Ultralytics downloads `yolov8n.pt` (small nano model, good for CPU demos). Weights are gitignored.

## How to run — video file

Place a video in `data/input/` (e.g. `sample.mp4`), then:

```powershell
# Detection only
.\.venv\Scripts\python.exe scripts\run_detection.py --source data\input\sample.mp4

# Detection + tracking + density (recommended demo)
.\.venv\Scripts\python.exe scripts\run_tracking.py --source data\input\sample.mp4

# Headless, limit frames, save annotated video
.\.venv\Scripts\python.exe scripts\run_tracking.py --source data\input\sample.mp4 --no-show --max-frames 60 --save-video
```

Press `q` or `Esc` to stop a live window.

## How to run — webcam

```powershell
.\.venv\Scripts\python.exe scripts\run_tracking.py --source 0
.\.venv\Scripts\python.exe scripts\run_detection.py --source 0
```

If `--source` is omitted and `data/input/` has no video, scripts default to webcam `0`.

## Python API (backend integration prep)

```python
from cv import CVConfig, CrowdSafePipeline

config = CVConfig(
    model_path="yolov8n.pt",
    confidence_threshold=0.35,
    tracker_backend="bytetrack",  # or "iou"
    show_visualization=False,
)
pipeline = CrowdSafePipeline(config)

# Single frame (BGR numpy array from OpenCV)
result = pipeline.process_frame(frame, frame_id=0, timestamp=0.0)
print(result.to_dict())

# Video / webcam — generator (does not keep all frames in memory unless collect=True)
for frame_result in pipeline.process_video("data/input/sample.mp4"):
    # send frame_result.to_dict() to your API later
    pass
```

## Example output

```json
{
  "frame_id": 120,
  "timestamp": 4.0,
  "person_count": 17,
  "tracks": [
    {
      "track_id": 3,
      "bbox": [120.5, 80.2, 200.1, 320.0],
      "confidence": 0.91,
      "class_id": 0,
      "class_name": "person"
    }
  ],
  "active_track_ids": [3],
  "crowd_density": 0.18,
  "occupancy_status": "low",
  "frame_width": 1280,
  "frame_height": 720,
  "source": "data/input/sample.mp4"
}
```

Per-run files under `data/output/`:

- `frames.jsonl` — one JSON object per frame
- `summary.json` — clip-level summary (when using `run_tracking.py`)
- `annotated.mp4` — optional debug video (`--save-video`)

## Track IDs

- Each person gets a **persistent integer `track_id`** while the tracker can associate their box across consecutive frames.
- Default backend: **ByteTrack** via Ultralytics `model.track(..., tracker="bytetrack.yaml", persist=True)`.
- Alternative: **`iou`** — greedy IoU association with a miss buffer (used heavily in unit tests; useful on constrained CPU).
- IDs are **not** permanent biometric identities. Re-entry after leaving the frame (or long occlusion) may assign a **new** ID. That is expected for this MVP.

## Crowd density / occupancy

This MVP does **not** claim physically accurate people/m². There is no camera calibration or real-world ROI in the repo.

**Default for demos (`density_mode="count"`):**

```text
crowd_density = min(1.0, person_count / max_expected_people)
```

**Alternative (`density_mode="bbox_area"`):**

```text
crowd_density = min(1.0, sum(bbox_areas) / (frame_width * frame_height * density_scale))
```

`occupancy_status` maps the 0–1 value through `density_low` / `density_high` → `low` | `medium` | `high`.

The live HUD shows **OCCUPANCY** status (not a raw `Density: 1.00` readout). Optional `--show-rel-occupancy` adds a relative occupancy percentage labeled as such.

## Tracking analytics

`TrackingAnalytics` runs after detection/tracking and is **independent of visualization**. It accumulates session-level metrics for later live-monitoring consumption.

Per-frame / session snapshot fields:

| Field | Meaning |
|-------|---------|
| `people_count` | Active people in the current frame |
| `unique_tracks` | Distinct track IDs seen so far |
| `max_people` | Peak simultaneous count |
| `average_people` | Mean simultaneous count over processed frames |
| `entries` | Estimated scene entries (new IDs, or re-entry after exit) |
| `exits` | Estimated scene exits (ID missing for `exit_grace_frames`) |
| `occupancy` | `LOW` / `MEDIUM` / `HIGH` from CrowdAnalyzer |
| `crowd_trend` | Smoothed `RISING` / `STABLE` / `FALLING` |
| `tracks` | Per-track metadata: id, confidence, bbox, center, age, last_seen, **speed**, **direction** |

### Movement speed / direction

Uses persistent ByteTrack IDs and a short center-point history (`motion_history_len`):

- `speed_px_per_frame` — relative speed in **pixels per frame** (not m/s; no camera calibration)
- `velocity` — `[vx, vy]` in pixels/frame (image coords: +x right, +y down)
- `direction` — `E` / `NE` / `N` / `NW` / `W` / `SW` / `S` / `SE` or `STATIONARY`
- `direction_deg` — heading degrees (0 = East / +x)
- `is_stationary` — true when speed &lt; `stationary_speed_threshold`

Occluded / missing frames do **not** invent motion; the last estimate is frozen until the ID returns.

## Zone-based crowd analysis

Zones are **configurable** (JSON file, config dicts, or demo defaults). Assignment uses each track’s bounding-box **center**. Boundary points count as inside. Overlaps: `zone_overlap_mode=first` (default) or `all`.

Per zone:

| Field | Meaning |
|-------|---------|
| `people_count` / `track_ids` | Active people whose center is in the zone |
| `relative_density` | `min(1, count / capacity)` — relative, not people/m² |
| `occupancy` | `LOW` / `MEDIUM` / `HIGH` from density thresholds |
| `average_speed_px_per_frame` | Mean of member track speeds (px/frame) |
| `dominant_direction` | Mode of non-stationary directions |
| `stationary_percentage` | Share of stationary tracks in the zone |

```powershell
# Demo defaults: normalized left / center / right thirds
.\.venv\Scripts\python.exe scripts\run_tracking.py --source data\input\sample.mp4 --demo --zones data\input\zones.json --no-show --max-frames 120
```

Example zone payload (inside `analytics.zones`):

```json
{
  "zone_id": "center",
  "name": "Center",
  "people_count": 7,
  "track_ids": [3, 5, 8],
  "relative_density": 0.467,
  "occupancy": "MEDIUM",
  "average_speed_px_per_frame": 2.15,
  "dominant_direction": "E",
  "stationary_percentage": 28.57,
  "capacity": 15
}
```

Example:

```json
{
  "frame": 285,
  "people_count": 19,
  "unique_tracks": 29,
  "max_people": 19,
  "average_people": 17.8,
  "entries": 8,
  "exits": 5,
  "occupancy": "HIGH",
  "crowd_trend": "RISING"
}
```

Outputs:

- `data/output/analytics.json` — final session snapshot
- `data/output/frames.jsonl` — each line may include an `analytics` object
- `FrameResult.analytics` / `result.to_dict()["analytics"]` in Python

Trend uses a sliding window (`trend_window`, default 30 frames) so a single noisy frame does not flip the label. Entries/exits use an exit grace period (`exit_grace_frames`, default 15) so brief occlusions are not counted as exits.

## Visualization / demo mode

```powershell
# Clean hackathon presentation (recommended)
.\.venv\Scripts\python.exe scripts\run_tracking.py --source data\input\sample.mp4 --demo --save-video

# Higher-quality detector for demos
.\.venv\Scripts\python.exe scripts\run_tracking.py --source data\input\sample.mp4 --demo --model yolov8s.pt --imgsz 960 --save-video
```

Demo mode uses thin boxes, compact `ID` labels, mild display-only brightness enhancement for dark video, and a HUD like:

`PEOPLE: 19 | TRACKING: ACTIVE | OCCUPANCY: HIGH | FRAME: 285`

Detection always runs on the original frame; enhancement is applied only to the displayed/saved annotated copy. The source video is never overwritten.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

Tests use fakes / IoU tracking only — **no webcam and no network model download required**.

## Known limitations

- Person-only COCO class filtering; other objects are ignored by design.
- Relative occupancy ≠ calibrated crowd density.
- Track IDs can break under heavy occlusion, motion blur, or crowded overlaps.
- Entry/exit counts are **estimates** from track ID appearance/disappearance (with a grace window), not door-line crossings.
- Re-identification after long occlusion may create a new track ID → extra entry.
- Movement speed is **pixel-relative** (px/frame), not physically calibrated speed.
- Zone density is **relative to capacity**, not calibrated people/m².
- `yolov8n` favors speed over accuracy; swap `model_path` for a larger YOLO weight if needed.
- Webcam index and OpenCV backend vary by machine.
- No backend HTTP API in this module (by design for this assignment).
- Simulation and frontend are out of scope here.

## Branch

Work lives on `feature/crowd-detection-tracking`. Do not mix unrelated backend/frontend/simulation work into this module.
# CrowdSafe

## Canonical prevention demo

Run the deterministic simulation and prevention recommendation:

```powershell
python -m backend.demo
```

## MVP dashboard

Install dependencies and launch the Streamlit dashboard from the repository root:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
```

The dashboard visualizes the fixed, verified canonical scenario at t=100s. It is
not live data and does not modify the simulation or Prevention Engine.
