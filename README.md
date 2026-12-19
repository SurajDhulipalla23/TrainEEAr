# TrainEEAr
Tool tracking for an Endoscopic Endonasal Approach trainer for neurosurgical residents.

## What's the Issue?
* Endonasal Endoscopic Approaches (EEAs) are technically challenging and popular minimally invasive approaches to sinonasal and skull base lesions in both Neurosurgery (NSU) and Otolaryngology (ENT)
* NSU & ENT residents have a lower comfort level in these approaches than in open cases, due to the movements, dangers, and lack of training modalities

## Components of the TrainEEAr
* Anatomically correct anterior and middle cranial fossa (skull base), and sinus structures
  * Skull base obtained from a CT scan, which was then rendered into a segmented 3D model using 3D Slicer
  * Superior and posterior skull removed for computer vision and electrical access
  * PLA 3D printing
* Computer vision tool tracking to measure tooltip movement and instruct the resident how to match an expert
* Electronics to detect tool contact with expert-selected "no go zones" (ICAs, optic nerves, cavernous sinuses)

This repository holds the tool-tracking software and its evaluation harness.

## Install

```bash
pip install -e ".[dev]"
```

Requires Python 3.10 or newer.

## Track a tool

```bash
traineear track                      # live from camera 0
traineear track recording.mp4 --trail --save tracked.mp4
```

`--method` selects the pipeline:

| Method | Detector | Filter |
|---|---|---|
| `topmost` | Topmost pixel of the largest dark contour (the original heuristic) | none |
| `topmost+legacy-kf` | same | Kalman filter as originally configured |
| `topmost+kf` | same | constant-velocity Kalman, real time steps, gating, coasting |
| `shaft` | Elongated dark region entering from the image border, followed along its axis | none |
| `shaft+kf` (default) | same | constant-velocity Kalman, real time steps, gating, coasting |

The three original scripts map onto this command: `tool_tracker.py` is
`--method topmost --gold`, `filtered_tool_tracker.py` is
`--method topmost+legacy-kf`, and `tool_tracker_line.py` adds `--trail`.

## Evaluate against ground truth

A labelled session is a directory with a `video.*` file and a `labels.csv`
(`frame,visible,occluded,x,y`). To label a recording, click the tooltip on
every fifth frame:

```bash
traineear label data/phantom/session01 --every 5
```

Then score every method on every session under a directory:

```bash
traineear eval data/phantom --out results/phantom
```

This writes `results.md`, `results.json` and an error-curve figure. Metrics:
detection rate, false outputs when the tool is out of view, accuracy within a
pixel tolerance (a miss counts as a failure), median and 95th-percentile error,
error on occluded frames, jitter, and per-frame latency.

## Results so far: synthetic sequences only

There are no labelled recordings from the phantom yet, so nothing below is
performance on the device. Until there are, the harness runs on seven rendered
sequences, each isolating one condition that breaks threshold tracking. They
show how each method responds to a condition, under an appearance model chosen
by hand.

```bash
traineear eval --synthetic --out results/synthetic
```

| Method | Accuracy @ 10 px | Median error (px) | P95 error (px) | False outputs (tool absent) |
|---|---|---|---|---|
| `topmost` | 38.9% | 31.9 | 439.5 | 53.6% |
| `topmost+legacy-kf` | 38.3% | 31.9 | 438.4 | 53.6% |
| `topmost+kf` | 39.1% | 30.1 | 434.2 | 53.6% |
| `shaft` | 82.0% | 0.9 | 117.7 | 0.0% |
| `shaft+kf` | 83.2% | 1.2 | 75.7 | 2.7% |

![Share of frames within an error tolerance, by method](results/synthetic/error_curve_synthetic.png)

Accuracy @ 10 px by condition:

| Condition | `topmost` | `shaft` | `shaft+kf` |
|---|---|---|---|
| Tool from the bottom, nothing else dark | 100.0% | 100.0% | 100.0% |
| Tool from the side | 0.0% | 100.0% | 100.0% |
| Dark cavities in view | 0.0% | 81.3% | 84.0% |
| Tissue in front of the tool | 66.3% | 75.0% | 79.3% |
| Tool leaves and re-enters | 100.0% | 97.6% | 98.8% |
| Specular glare | 9.0% | 77.3% | 76.7% |
| All of the above, from the side | 0.0% | 36.1% | 36.9% |

What these runs show:

* The original heuristic is correct only when the tool is the largest dark
  region and points up the image. A side entry or one dark cavity takes it to 0%.
* Most of the gain comes from the detector, not the filter. On clean
  detections the original Kalman configuration smooths about as well as the
  new one. The new filter earns its place by rejecting detections that jump to
  another contour (lower P95 error) and by carrying the track through short
  dropouts.
* The threshold detector still fails when a cavity merges with the shaft, when
  glare washes out the tip itself, and when several conditions combine (37%).
  That is the case for a learned keypoint model, which this harness is built to
  compare against the same ground truth.

Full tables are in [results/synthetic/results.md](results/synthetic/results.md).

## Not done yet

* Labelled recordings inside the phantom, and results on them.
* Kalman noise parameters fitted from data. The defaults are starting values.
* Errors in millimetres. That needs camera calibration and a second view;
  pixel error from one camera is not a physical distance.
* A learned tooltip detector as a further method.
* Comparing a resident's tool path with an expert's.
* The no-go-zone electronics (firmware and schematic are not in this repository).

## Tests

```bash
pytest
```

## Short YouTube Demo
The original tool-tracking algorithm, outside the device:
<https://youtube.com/shorts/aZmWDemw04g?feature=shared>
