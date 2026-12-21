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

Six laparoscopic colorectal surgeries, 356 annotated frames, 640x480. The
dataset's training set has four surgeries (OP1 to OP4, 45 annotated frames
each, with reference masks). Its test set has about 15 further annotated
frames of each of those four, from the seconds that follow, and two more
surgeries (OP5 and OP6, 59 frames each), with point annotations only.

The annotated point is the end of the shaft, where it meets the jaws. Where a
frame has two instruments, an output is scored against the nearer one, which
favours a single-point tracker.

| Method | Detection rate | Accuracy @ 10 px | Median error (px) | P95 error (px) |
|---|---|---|---|---|
| `topmost` | 100.0% | 0.0% | 413.2 | 617.7 |
| `topmost+legacy-kf` | 100.0% | 0.0% | 412.4 | 620.1 |
| `topmost+kf` | 100.0% | 0.0% | 414.6 | 617.7 |
| `shaft` | 57.3% | 1.1% | 339.7 | 530.2 |
| `shaft+kf` | 65.4% | 1.1% | 322.7 | 532.1 |
| `learned` | 30.1% | 17.4% | 8.2 | 24.2 |
| `learned+kf` | 49.7% | 15.4% | 16.2 | 211.2 |

The learned rows are leave-one-surgery-out: each surgery is scored by a model
trained only on the other five, and every recording of a surgery is held out
together. Errors are over frames where a method gave an output; accuracy
counts a missing output as a failure.

#### Why the threshold methods fail

All five share one premise, that the tool is the dark region of the image.
On the four surgeries that have reference masks:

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
used only as an auxiliary training signal. Each model is trained on about 296
annotated frames with flips, rotation, scaling and colour jitter; frames
without a reference mask train the heatmap only. The detection threshold is
set per model so that 95% of its own training frames produce an output; no
held-out frame is used to set it.

It is accurate when it is confident and silent otherwise: an 8 px median
error on the 30% of unseen-surgery frames where it reports, against about
320 px for the best threshold method. That is still far from a usable
tracker, and it depends heavily on the surgery:

| Held-out surgery | Frames | `learned` detection rate | `learned` accuracy @ 10 px | `learned+kf` detection rate | `learned+kf` accuracy @ 10 px |
|---|---|---|---|---|---|
| OP1 | 60 | 48% | 40.0% | 63% | 40.0% |
| OP2 | 60 | 15% | 5.0% | 28% | 5.0% |
| OP3 | 58 | 50% | 24.1% | 79% | 17.2% |
| OP4 | 60 | 58% | 26.7% | 85% | 23.3% |
| OP5 | 59 | 8% | 8.5% | 41% | 6.8% |
| OP6 | 59 | 0% | 0.0% | 2% | 0.0% |

OP5 and OP6 are the cleanest test here: the training configuration was fixed
before any model was scored on them. Together they come to 4.2% within 10 px
(5 of 118 frames). In the frames inspected they are close-up views of a
bloodier field, with the shaft end often at the edge of the image, unlike the
wider views in OP1 to OP4.

The Kalman filter raises how often a point is reported from 30% to 50% by
coasting between confident detections, but the extra points are mostly wrong:
accuracy falls from 17.4% to 15.4% and the P95 error rises from 24 px to
211 px.

#### Did more training surgeries help?

An earlier run trained each model on three surgeries (135 frames, the
training set only). Both runs used about 3,200 training steps, and the
comparison below is on frames both can be scored on:

| Frames | Training surgeries | `learned` detection rate | `learned` accuracy @ 10 px | `learned+kf` accuracy @ 10 px | Peak within 10 px, no threshold |
|---|---|---|---|---|---|
| OP1 to OP4, training set (180) | 3 | 22.2% | 15.6% | 19.4% | 45.6% |
| OP1 to OP4, training set (180) | 5 | 44.4% | 27.8% | 24.4% | 46.7% |
| OP1 to OP4, test set (58) | 3 | 12.1% | 5.2% | 6.9% | 27.6% |
| OP1 to OP4, test set (58) | 5 | 37.9% | 12.1% | 12.1% | 29.3% |

Accuracy rose because the models report about twice as often, not because
they look in a better place: the heatmap peak is within 10 px of a shaft end
about as often as before. With the same step budget spread over twice the
data, the five-surgery models fit their training frames less tightly, so
their calibrated thresholds are lower (0.60 to 0.69, against 0.73 to 0.80).
How much of the gain is the lower threshold and how much is higher confidence
on unseen frames was not measured.

The limit remains generalisation to a new surgery. Locating the heatmap peak
without the threshold, on each model's training frames and on the surgery it
never saw:

| Model | Frames | Reported | Median peak height | Peak within 10 px | Median peak error (px) |
|---|---|---|---|---|---|
| Without OP1, on its training frames | 296 | 95% | 0.89 | 96% | 3.6 |
| Without OP1, on OP1 (unseen) | 60 | 48% | 0.61 | 55% | 9.3 |
| Without OP2, on its training frames | 296 | 95% | 0.91 | 94% | 3.9 |
| Without OP2, on OP2 (unseen) | 60 | 15% | 0.41 | 38% | 18.7 |
| Without OP3, on its training frames | 298 | 95% | 0.90 | 93% | 3.0 |
| Without OP3, on OP3 (unseen) | 58 | 50% | 0.69 | 34% | 13.3 |
| Without OP4, on its training frames | 296 | 95% | 0.90 | 93% | 3.1 |
| Without OP4, on OP4 (unseen) | 60 | 58% | 0.65 | 42% | 11.3 |
| Without OP5, on its training frames | 297 | 95% | 0.88 | 93% | 3.4 |
| Without OP5, on OP5 (unseen) | 59 | 8% | 0.37 | 41% | 12.5 |
| Without OP6, on its training frames | 297 | 95% | 0.91 | 93% | 3.3 |
| Without OP6, on OP6 (unseen) | 59 | 0% | 0.05 | 3% | 169.4 |

Each model puts the peak within 10 px on 93% to 96% of its training frames and
on 3% to 55% of a surgery it has not seen. Five surgeries from one dataset are
still too few to learn what an instrument looks like in a sixth. The
unseen-surgery rows are a diagnostic, not an operating point: picking a
threshold from them would be selecting on the test surgeries.

#### Runs

Three training runs were made, and all three were scored on the same 180
held-out frames of OP1 to OP4:

| Run | Training surgeries per model | Training | Threshold | `learned` detection rate | `learned` accuracy @ 10 px | `learned+kf` accuracy @ 10 px |
|---|---|---|---|---|---|---|
| 1 | 3 | 60 epochs, full resolution | fixed at 0.3 | 18.9% | 7.8% | 8.9% |
| 2 | 3 | 200 epochs (3,200 steps), half resolution | calibrated on training frames | 22.2% | 15.6% | 19.4% |
| 3 (reported above) | 5 | 3,200 steps, half resolution | calibrated on training frames | 44.4% | 27.8% | 24.4% |

Run 1 underfitted its own training frames (peak within 10 px on 59% to 76% of
them), which is why the schedule and threshold were changed; that decision
used training frames only. Run 3 changed only the data, and its step budget
was set to match run 2 before training. Results of the earlier runs are kept
in [results/endovis15-learned-run1](results/endovis15-learned-run1/results.md)
and [results/endovis15-learned-run2](results/endovis15-learned-run2/results.md).
One seed per run, so the run-to-run spread is not measured, and the
per-surgery numbers are the ones to read.

Full tables are in [results/endovis15/results.md](results/endovis15/results.md).

#### Reproducing

Download `Tracking_Rigid_Training.zip`, `Tracking_Rigid_Testing_Revision.zip`
(2 GB each) and `Tracking_Rigid_Testing_GT.zip` from the
[EndoVis'15 instrument sub-challenge data page](https://endovissub-instrument.grand-challenge.org/Data/)
and extract them. With `DATA` set to the extracted `Training` directory,
`TEST` to the extracted `Testing` directory and `GT` to the directory of
ground-truth CSV files:

```bash
python -m traineear.endovis $DATA                             # why the threshold methods fail
traineear train-endovis $DATA --test $TEST $GT --steps 3200 --out models/endovis15-loso
traineear eval --endovis15 $DATA --endovis15-test $TEST $GT --learned models/endovis15-loso --out results/endovis15
python -m traineear.learned $DATA models/endovis15-loso --test $TEST $GT   # training fit against unseen surgery
```

Leave out `--test` and `--endovis15-test` to use the training set alone, as
run 2 did. Training takes 10 to 14 minutes per model on an Apple M3 Pro.
Run 1 used `--epochs 60 --scale 1.0` and a fixed threshold of 0.3; it predates
the calibrated threshold, so the current command does not reproduce it exactly.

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

* Training data from other sources for the learned detector. Going from
  three to five training surgeries of this dataset did not improve where it
  looks in an unseen surgery; other public instrument datasets, with more
  varied instruments and views, are the obvious additions.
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
