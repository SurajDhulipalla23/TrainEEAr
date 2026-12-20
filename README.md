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

Requires Python 3.10 or newer. The learned detector also needs PyTorch:

```bash
pip install -e ".[dev,learned]"
```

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
| `learned` | Heatmap network trained on annotated surgery (needs `--checkpoint`) | none |
| `learned+kf` | same | constant-velocity Kalman, real time steps, gating, coasting |

The three original scripts map onto this command: `tool_tracker.py` is
`--method topmost --gold`, `filtered_tool_tracker.py` is
`--method topmost+legacy-kf`, and `tool_tracker_line.py` adds `--trail`.

## Evaluate against ground truth

A labelled session is a directory with a `video.*` file and a `labels.csv`
(`frame,visible,occluded,x,y`). To label a recording, click the tooltip on
every fifth frame:

```bash
traineear label data/session01 --every 5
```

Then score every method on every session under a directory:

```bash
traineear eval data --out results/my-sessions
```

This writes `results.md`, `results.json` and an error-curve figure. Metrics:
detection rate, false outputs when the tool is out of view, accuracy within a
pixel tolerance (a miss counts as a failure), median and 95th-percentile error,
error on occluded frames, jitter, and per-frame latency.

## Results

There are no recordings from the physical trainer, and none will be added, so
this repository does not report device performance. It reports two things: how
the methods do on real surgical video from a public dataset, and how they
respond to controlled conditions in rendered sequences.

### Real surgery: EndoVis'15 rigid instruments

Four laparoscopic colorectal surgeries, 45 annotated frames each (180 in
total), 640x480. The annotated point is the end of the shaft, where it meets
the jaws. Where a frame has two instruments, an output is scored against the
nearer one, which favours a single-point tracker.

| Method | Detection rate | Accuracy @ 10 px | Median error (px) | P95 error (px) |
|---|---|---|---|---|
| `topmost` | 100.0% | 0.0% | 433.1 | 621.9 |
| `topmost+legacy-kf` | 100.0% | 0.0% | 432.0 | 625.3 |
| `topmost+kf` | 100.0% | 0.0% | 433.1 | 621.9 |
| `shaft` | 63.3% | 1.7% | 289.7 | 530.4 |
| `shaft+kf` | 66.1% | 1.7% | 289.5 | 556.4 |
| `learned` | 22.2% | 15.6% | 6.0 | 16.9 |
| `learned+kf` | 45.0% | 19.4% | 11.3 | 136.7 |

The learned rows are leave-one-surgery-out: each surgery is scored by a model
trained only on the other three. Errors are over frames where a method gave
an output; accuracy counts a missing output as a failure.

#### Why the threshold methods fail

All five share one premise, that the tool is the dark region of the image:

| Surgery | Shaft pixels kept by the dark threshold | Thresholded pixels on an instrument |
|---|---|---|
| OP1 | 51% | 34% |
| OP2 | 58% | 10% |
| OP3 | 19% | 24% |
| OP4 | 0% | 0% |

Real shafts are grey or carry white lettering, and most dark pixels are
shadow or the black surround of the endoscope view. No change to contour
selection or filtering can recover a tool the segmentation never finds.

#### The learned detector

A ResNet-18 encoder (ImageNet weights) with a small top-down decoder predicts
a heatmap that peaks at the end of each shaft, plus a shaft/jaw segmentation
used only as an auxiliary training signal. It is trained on 135 annotated
frames per fold with flips, rotation, scaling and colour jitter. The detection
threshold is set per model so that 95% of its own training frames produce an
output; no held-out frame is used to set it.

It is accurate when it is confident and silent otherwise: a 6 px median error
on the 22% of unseen-surgery frames where it reports, against about 290 px for
the best threshold method. That is still far from a usable tracker. By surgery:

| Held-out surgery | `learned` detection rate | `learned` accuracy @ 10 px | `learned+kf` detection rate | `learned+kf` accuracy @ 10 px |
|---|---|---|---|---|
| OP1 | 16% | 15.6% | 36% | 15.6% |
| OP2 | 0% | 0.0% | 4% | 2.2% |
| OP3 | 36% | 20.0% | 64% | 22.2% |
| OP4 | 38% | 26.7% | 76% | 37.8% |

The limit is generalisation to a new surgery, not fitting. Locating the
heatmap peak without the threshold, on each model's training frames and on the
surgery it never saw:

| Model | Frames | Reported | Median peak height | Peak within 10 px | Median peak error (px) |
|---|---|---|---|---|---|
| Without OP1, on its training frames | 135 | 95% | 0.93 | 99% | 2.6 |
| Without OP1, on OP1 (unseen) | 45 | 16% | 0.51 | 49% | 11.1 |
| Without OP2, on its training frames | 135 | 95% | 0.96 | 99% | 2.5 |
| Without OP2, on OP2 (unseen) | 45 | 0% | 0.36 | 31% | 58.1 |
| Without OP3, on its training frames | 135 | 95% | 0.94 | 99% | 2.3 |
| Without OP3, on OP3 (unseen) | 45 | 36% | 0.71 | 42% | 10.6 |
| Without OP4, on its training frames | 135 | 95% | 0.92 | 98% | 2.5 |
| Without OP4, on OP4 (unseen) | 45 | 38% | 0.67 | 60% | 6.9 |

Each model puts the peak within 10 px on 98% to 99% of its training frames and
on 31% to 60% of a surgery it has not seen, and its confidence falls with it,
so the calibrated threshold silences most unseen frames. Three surgeries are
too few to learn what an instrument looks like in a fourth. The unseen-surgery
rows are a diagnostic, not an operating point: picking a threshold from them
would be selecting on the test surgeries.

The Kalman filter roughly doubles how often a point is reported by coasting
between confident detections, at the cost of larger errors while it coasts
(P95 136.7 px against 16.9 px).

Two training runs were made, and both looked at the same held-out surgeries:

| Run | Training | Threshold | `learned` detection rate | `learned` accuracy @ 10 px | `learned+kf` accuracy @ 10 px |
|---|---|---|---|---|---|
| 1 | 60 epochs, full resolution | fixed at 0.3 | 18.9% | 7.8% | 8.9% |
| 2 (reported above) | 200 epochs, half resolution | calibrated on training frames | 22.2% | 15.6% | 19.4% |

Run 1 underfitted its own training frames (peak within 10 px on 59% to 76% of
them), which is why the schedule and threshold were changed; that decision
used training frames only. Its results are kept in
[results/endovis15-learned-run1](results/endovis15-learned-run1/results.md).
One seed per run, so the run-to-run spread is not measured, and with four
surgeries the per-surgery numbers are the ones to read.

Full tables are in [results/endovis15/results.md](results/endovis15/results.md).

#### Reproducing

Download `Tracking_Rigid_Training.zip` (2 GB) from the
[EndoVis'15 instrument sub-challenge data page](https://endovissub-instrument.grand-challenge.org/Data/)
and extract it. With `DATA` set to the extracted `Training` directory:

```bash
traineear eval --endovis15 $DATA --out results/endovis15      # threshold methods
python -m traineear.endovis $DATA                             # why they fail
traineear train-endovis $DATA --out models/endovis15-loso     # one model per held-out surgery
traineear eval --endovis15 $DATA --learned models/endovis15-loso --out results/endovis15
python -m traineear.learned $DATA models/endovis15-loso       # training fit against unseen surgery
```

Training takes about 7 minutes per model on an Apple M3 Pro (measured on the
first fold). Run 1 used `--epochs 60 --scale 1.0` and a fixed threshold of
0.3; it predates the calibrated threshold, so the current command does not
reproduce it exactly.

The dataset ships without a licence statement, so none of its images and no
trained weights are in this repository. Reference: Bodenstedt et al.,
"Comparative evaluation of instrument segmentation and tracking methods in
minimally invasive surgery", 2018.

### Controlled conditions: synthetic sequences

Seven rendered sequences, each isolating one condition that breaks threshold
tracking, with a dark tool on a bright background. That is the regime the
threshold methods were designed for, and the appearance model is chosen by
hand, so these numbers show how each method responds to a condition when its
premise holds. They say nothing about real surgery, as the table above shows.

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
* Even here the threshold detector fails when a cavity merges with the shaft,
  when glare washes out the tip itself, and when several conditions combine
  (37%).

Full tables are in [results/synthetic/results.md](results/synthetic/results.md).

## Not done yet

* More training surgeries for the learned detector. With three per fold it
  does not generalise to a fourth; the dataset's test set and other public
  instrument datasets are the obvious additions.
* Several seeds per configuration, to measure run-to-run spread.
* Kalman noise parameters fitted from data. The defaults are starting values.
* Errors in millimetres. That needs camera calibration and a second view;
  pixel error from one camera is not a physical distance.
* Comparing a resident's tool path with an expert's.
* The no-go-zone electronics (firmware and schematic are not in this repository).

## Tests

```bash
pytest
```

The learned-detector tests need PyTorch and are skipped without it, as they
are in CI.

## Short YouTube Demo
The original tool-tracking algorithm, outside the device:
<https://youtube.com/shorts/aZmWDemw04g?feature=shared>
