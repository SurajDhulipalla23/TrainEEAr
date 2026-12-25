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

## Findings

![The learned tracker following an instrument in a phantom procedure](docs/tracker_phantom.gif)

*The learned tracker (cyan dot, five outputs a second, with its last second
as a trail) on a surgeon it was not trained on. The white ring and the
outline are the reference, annotated once a second. The clip was chosen by
rule, not by eye: the video with the median accuracy of the fifteen, and its
first ten seconds in which an instrument is annotated throughout. Frames from
the pituitary phantom dataset of Das et al. (2024), CC BY-NC-SA 4.0; see
[Licence](#licence).*

The question this repository set out to answer: can a tool tracker for this
trainer support objective grading of a resident's technique? It is answered
on public data only, because there are no recordings from the physical
trainer.

| Question | Answer | Evidence |
|---|---|---|
| Does the original threshold tracker work on real endoscopic video? | No | The original heuristic is within 10 px of the instrument on 0% of frames, on six real surgeries and on fifteen phantom procedures; the improved threshold method reaches 1% at best. On the phantom the original reports a point on 99.9% of frames that have no instrument. |
| Can a learned detector follow an instrument for a surgeon it has never seen? | On a phantom of this approach, yes for presence, roughly for position | It reports on 92% of frames with an instrument and 13% of frames without. Median tip error is 21.5 px, about 3% of the view width. |
| Does it carry over to a different surgery? | No | Across six laparoscopic surgeries it is within 10 px on 17% of frames, and on 4% for the two surgeries held back until the configuration was fixed. |
| Is the tracker good enough to compute grading metrics from? | Yes, on the phantom | Time in view, path length, speed and smoothness from the tracker rank the fifteen surgeons as the annotations do (rank correlation 0.92 to 0.97, with 95% intervals that stay at 0.66 or higher) and are typically within 6% to 8%. |
| Do those metrics relate to skill? | Time in view leans that way; motion does not | Experts have an instrument in view for a median 63% of the procedure, novices 45%. With fifteen surgeons that is suggestive, not established (p = 0.10 to 0.13 for expert against novice). Path length, speed and smoothness show no relation. |

![Each grading metric from the tracker against the same metric from the annotations, one point per surgeon](results/pituitary-phantom-grading/agreement.png)

So: automatic tracking is not the obstacle to grading on a phantom of this
approach. A detector trained on twelve surgeons reproduces, for a
thirteenth, the metrics computed from an annotator's outlines. What the data cannot yet say is which
metrics mean skill; of the two criteria tested, only time in view shows a
sign of it, and fifteen surgeons are too few to settle that.

Nothing here grades anyone. The metric definitions are provisional, no
threshold is set, and every result is reported as "needs review". Details
and limits are under [Results](#results); what was left out is under
[Out of scope](#out-of-scope).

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
this repository does not report device performance. It reports three things:
how the methods do on real surgical video from a public dataset, how they do
on public videos of the endonasal approach performed on a bench-top phantom
(the closest public data to the trainer), and how they respond to controlled
conditions in rendered sequences. For the phantom videos it also reports
whether the tracker's output is good enough to compute grading metrics from.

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

### An endonasal phantom: 15 surgeons on a bench-top model

The pituitary phantom dataset of Das et al. (2024): fifteen videos of the
nasal phase of the endoscopic transsphenoidal approach, each by a different
surgeon (ten novices, five experts) on a commercial bench-top phantom,
1280x720 at 25 frames per second, about three hours in total. One frame per
second is annotated with an outline of each instrument, or marked as having no
instrument in view.

The dataset does not label tips. The target here is derived from each
outline: the vertex farthest from where the outline meets the edge of the
endoscope view, that is, the far end of the visible part of the instrument.
It is a definition, not ground truth. Frames are cropped to the endoscope
view, which is 620 to 820 px wide depending on the video.

| Annotated frames | Count |
|---|---|
| Instrument with a derived tip | 5,112 |
| No instrument in view | 5,824 |
| Instrument in view but no tip derivable (not scored) | 63 |

Every method was run on every fifth video frame and scored on the annotated
ones:

| Method | Detection rate | False outputs (no instrument) | Accuracy @ 10 px | Median error (px) | P95 error (px) |
|---|---|---|---|---|---|
| `topmost` | 100.0% | 99.9% | 0.0% | 430.4 | 623.0 |
| `topmost+legacy-kf` | 100.0% | 99.9% | 0.0% | 426.8 | 621.0 |
| `topmost+kf` | 100.0% | 99.9% | 0.0% | 431.1 | 624.3 |
| `shaft` | 16.4% | 12.4% | 0.0% | 463.7 | 714.8 |
| `shaft+kf` | 20.5% | 15.1% | 0.0% | 435.6 | 707.7 |
| `learned` | 92.4% | 12.8% | 19.4% | 21.5 | 127.1 |
| `learned+kf` | 97.2% | 21.6% | 19.1% | 23.2 | 205.7 |

![Share of frames within an error tolerance, by method](results/pituitary-phantom/error_curve_recorded.png)

The learned rows are five-fold by surgeon: the videos are split into five
folds of three (one expert and two novices each), and each video is scored by
a model trained only on the twelve surgeons in the other four folds. It is
the network described above, trained on 8,300 to 9,100 annotated frames per
model, including the frames with no instrument.

What these runs show:

* The threshold methods fail here as they do on EndoVis. The original
  heuristic reports a point on every frame, instrument or not, about 430 px
  from the tip.
* The learned detector finds the instrument but does not place the tip
  precisely. It reports on 92% of frames that have an instrument and on 13%
  of frames that do not, so its in-view decision is right on about 90% of
  annotated frames. Its typical error is 21 px, about 3% of the view width:
  19% of instrument frames are within 10 px, 43% within 20 px and 75% within
  50 px.
* The Kalman filter does not help. It raises detections from 92% to 97% and
  false outputs from 13% to 22%, most likely because it coasts on after the
  instrument has left the view.

Per video, for `learned`:

| Video | Surgeon | Frames (instrument / none) | Detection rate | False outputs | Accuracy @ 10 px | Median error (px) | P95 error (px) |
|---|---|---|---|---|---|---|---|
| 1 | novice | 451 / 334 | 97% | 5% | 22.0% | 19.2 | 106.2 |
| 2 | novice | 602 / 746 | 95% | 21% | 18.1% | 25.0 | 177.0 |
| 3 | expert | 237 / 138 | 93% | 20% | 19.0% | 20.9 | 100.4 |
| 4 | expert | 218 / 323 | 96% | 12% | 16.1% | 26.3 | 154.3 |
| 5 | expert | 353 / 132 | 99% | 3% | 31.2% | 15.1 | 53.4 |
| 6 | expert | 388 / 225 | 95% | 20% | 17.5% | 26.2 | 143.4 |
| 7 | novice | 183 / 609 | 93% | 9% | 27.3% | 16.6 | 86.8 |
| 8 | novice | 268 / 364 | 87% | 9% | 19.0% | 21.1 | 105.2 |
| 9 | novice | 165 / 214 | 88% | 15% | 15.8% | 21.5 | 193.3 |
| 10 | novice | 409 / 272 | 94% | 8% | 24.9% | 19.0 | 71.4 |
| 11 | novice | 410 / 322 | 95% | 7% | 17.6% | 22.3 | 85.6 |
| 12 | novice | 322 / 305 | 94% | 18% | 24.8% | 18.6 | 126.3 |
| 13 | novice | 281 / 939 | 94% | 14% | 16.0% | 23.8 | 99.0 |
| 14 | novice | 282 / 363 | 93% | 7% | 20.9% | 19.3 | 124.5 |
| 15 | expert | 543 / 538 | 78% | 16% | 7.9% | 31.2 | 167.7 |

Video 15 is the weakest. In the frames inspected it is darker and greyer than
the other fourteen.

#### The limit here is fit, not a new surgeon

On EndoVis each model located its training frames well and an unseen surgery
badly. Here it locates neither well. The heatmap peak, without the threshold,
on each model's training frames and on the three surgeons it never saw:

| Model | Frames | Reported | Median peak height | Peak within 10 px | Median peak error (px) |
|---|---|---|---|---|---|
| Without fold 1, on its training frames | 4,015 | 95% | 0.50 | 26% | 18.3 |
| Without fold 1, on fold 1 (unseen) | 1,097 | 95% | 0.45 | 22% | 20.6 |
| Without fold 2, on its training frames | 3,882 | 95% | 0.52 | 28% | 16.8 |
| Without fold 2, on fold 2 (unseen) | 1,230 | 94% | 0.46 | 17% | 25.9 |
| Without fold 3, on its training frames | 4,254 | 95% | 0.44 | 23% | 19.6 |
| Without fold 3, on fold 3 (unseen) | 858 | 96% | 0.45 | 28% | 16.4 |
| Without fold 4, on its training frames | 4,175 | 95% | 0.50 | 26% | 18.1 |
| Without fold 4, on fold 4 (unseen) | 937 | 92% | 0.44 | 18% | 25.2 |
| Without fold 5, on its training frames | 4,122 | 95% | 0.52 | 29% | 17.0 |
| Without fold 5, on fold 5 (unseen) | 990 | 84% | 0.25 | 13% | 28.0 |

The gap between seen and unseen surgeons is small, and both are far from the
93% to 96% the same network reached on its EndoVis training frames. Twelve
surgeons are enough for the detector to recognise an instrument in the view
of a thirteenth; what it has not learned is where on the instrument the
target is. Two causes are possible and were not separated:

* Training was short: 10,000 steps is about nine passes over the frames,
  against about 86 on EndoVis. The budget was fixed from a timing run before
  any model was scored, and was not revisited.
* The derived tip may not be a consistent target. The farthest vertex of an
  outline can move between the two jaws of an open instrument, or along a
  blunt end, from one frame to the next.

The low peak heights are why the calibrated thresholds are low (0.05 to 0.07,
against 0.60 to 0.69 on EndoVis).

One run, one seed. The dataset's paper reports segmentation and multi-object
tracking scores on instrument outlines, not tip error, so its numbers are not
comparable with these. Full tables are in
[results/pituitary-phantom/results.md](results/pituitary-phantom/results.md)
and [results/pituitary-phantom/learned_fit.md](results/pituitary-phantom/learned_fit.md).

#### Reproducing

Download the fifteen videos, `annotations.csv` and `mosats.csv` (9.7 GB) from
the [dataset record](https://doi.org/10.5522/04/26511049) into one directory.
With `PHANTOM` set to that directory:

```bash
traineear train-pituitary $PHANTOM --steps 10000 --out models/pituitary-5fold
traineear eval --pituitary $PHANTOM --learned models/pituitary-5fold --out results/pituitary-phantom
python -m traineear.learned --pituitary $PHANTOM models/pituitary-5fold   # training fit against unseen surgeons
```

Training takes about half an hour per model on an Apple M3 Pro, and the
evaluation about 80 minutes.

The dataset is licensed CC BY-NC-SA 4.0. Apart from the ten-second clip at
the top of this page, which carries that licence, none of its videos or
annotations and no trained weights are in this repository. Reference: Das et al.,
"Automated surgical skill assessment in endoscopic pituitary surgery using
real-time instrument tracking on a high-fidelity bench-top phantom", 2024,
[arXiv:2409.17025](https://arxiv.org/abs/2409.17025).

### From tracking to grading: time in view and path metrics

The trainer is meant to grade technique, so the question that matters is not
tip error but whether metrics computed from the tracker match the same
metrics computed from the annotations, and whether they relate to skill. The
phantom dataset allows both: it has an expertise label (five experts, ten
novices) and a skill score (mOSATS, 10 to 50) for each surgeon.

Two criteria from a draft resident assessment checklist for this approach
are computed. The checklist is not a validated instrument. It names the
criteria but not how to compute them, and neither does the dataset's paper,
so the definitions are provisional:

| ID | Criterion | Computed here as |
|---|---|---|
| `K-03` | Ratio of procedure time to instrument-visible time | Sampled frames divided by frames with an instrument in view. 1 means always in view. |
| `K-08` | Instrument motion: path length | Tip movement summed over consecutive samples that both have a tip, in widths of the endoscope view |
| `K-08` | Instrument motion: speed | Path length divided by the time over which it was measured |
| `K-08` | Instrument motion: smoothness | Mean jerk magnitude over runs of four or more consecutive tips. Lower is smoother. |

Every video is the nasal phase, as given by the dataset; no phase is
detected. Nothing is graded: `thresholds.yaml` holds the thresholds, all
unset, and `traineear grade` writes one JSON file per case in which every
result is marked "needs review".

#### Does the tracker reproduce the annotations' metrics?

Each surgeon is tracked by a model that never saw them. The tracker's values
are computed on the same once-per-second frames as the annotations', and
compared across the 15 videos:

| Metric | Rank correlation with annotation | Median relative difference | Median tracker / annotation |
|---|---|---|---|
| `K-03` ratio | 0.97 (0.86 to 1.00) | 6% (1% to 12%) | 0.95 |
| `K-08` path length | 0.96 (0.78 to 1.00) | 8% (5% to 17%) | 0.94 |
| `K-08` speed | 0.92 (0.66 to 1.00) | 8% (3% to 13%) | 0.93 |
| `K-08` smoothness (jerk) | 0.92 (0.67 to 0.99) | 8% (4% to 14%) | 0.93 |

Brackets here and below are 95% bootstrap intervals over the fifteen
surgeons (10,000 resamples). With fifteen cases they are approximate and
tend to be too narrow.

![Each metric from the tracker against the same metric from the annotations, one point per surgeon](results/pituitary-phantom-grading/agreement.png)

The tracker ranks the surgeons almost as the annotations do, and its values
are typically within 6% to 8%. The intervals put the rank correlation at
0.66 or higher for every metric. A 21 px tip error matters little here, because
between two samples a second apart the tip typically moves about 80 px. The
two videos furthest from the line on `K-03` (ratios above 4 from the
annotations, 3.1 and 3.5 from the tracker) are the ones with the least
instrument time, where false outputs weigh most.

With the Kalman filter the agreement is worse: path length comes out 38% too
long, because the filter keeps reporting a moving point after the instrument
has gone.

Two limits on this result. The reference tip is the same derived definition
the tracker was trained on, so this shows the tracker reproduces those
metrics, not that the derived tip is the right thing to measure. And at one
sample per second, smoothness is a coarse quantity for both.

#### Do the metrics relate to skill?

| Source | Metric | Median, experts | Median, novices | AUC (expert higher) | p | Rank correlation with skill score | p |
|---|---|---|---|---|---|---|---|
| Annotations | `K-03` ratio | 1.58 | 2.24 | 0.24 (0.00 to 0.60) | 0.13 | -0.50 (-0.91 to 0.09) | 0.06 |
| Annotations | `K-08` path length | 30.2 | 34.2 | 0.52 (0.16 to 0.86) | 0.95 | 0.19 (-0.41 to 0.76) | 0.49 |
| Annotations | `K-08` speed | 0.128 | 0.115 | 0.60 (0.22 to 0.94) | 0.59 | 0.04 (-0.58 to 0.58) | 0.89 |
| Annotations | `K-08` smoothness (jerk) | 0.355 | 0.332 | 0.64 (0.26 to 0.96) | 0.44 | 0.13 (-0.49 to 0.63) | 0.63 |
| Tracker, same frames | `K-03` ratio | 1.50 | 2.00 | 0.22 (0.00 to 0.54) | 0.10 | -0.58 (-0.91 to -0.01) | 0.03 |
| Tracker, same frames | `K-08` path length | 28.4 | 34.9 | 0.52 (0.18 to 0.86) | 0.95 | 0.17 (-0.41 to 0.68) | 0.55 |
| Tracker, same frames | `K-08` speed | 0.128 | 0.113 | 0.56 (0.24 to 0.90) | 0.77 | 0.06 (-0.50 to 0.56) | 0.83 |
| Tracker, same frames | `K-08` smoothness (jerk) | 0.348 | 0.313 | 0.60 (0.26 to 0.90) | 0.59 | 0.07 (-0.48 to 0.55) | 0.79 |

AUC is the chance that a random expert has a higher value than a random
novice; 0.5 is no separation. The p-values are two-sided permutation tests,
not corrected for the eight tests per source.

* `K-03` leans the way one would expect. Experts have an instrument in view
  for more of the procedure (a median of 63% of the time against 45%), and
  the ratio falls as the skill score rises. With fifteen surgeons this is
  suggestive, not established: experts and novices are not separated at the
  0.05 level from either source, and the correlation with the skill score
  would not survive a correction for the number of tests. The intervals say
  the same. For expert against novice they include 0.5, no separation, and
  for the skill score they include zero or barely exclude it.
* The `K-08` motion metrics show no relation to expertise or to the skill
  score, from the annotations or from the tracker.
* Both points match what the dataset's paper reports: time-based metrics
  predicted skill better than motion-based ones.
* The same conclusions follow from the tracker as from the annotations, on
  every metric.

Limits: fifteen surgeons, five of them experts, with expertise self-reported.
The share of time with an instrument in view had been looked at next to the
expertise labels before this analysis was fixed, so the `K-03` result is not
blind; the path metrics had not been computed. Path length and jerk depend
on the sampling rate, so values at one sample per second are not comparable
with the five per second in the per-case files. Full tables, including the
Kalman variant and the tracker at five samples per second, are in
[results/pituitary-phantom-grading/metrics.md](results/pituitary-phantom-grading/metrics.md).

```bash
traineear grade --pituitary $PHANTOM --learned models/pituitary-5fold --out results/pituitary-phantom-grading
```

Tracking takes about 40 minutes the first time; the per-frame tracks are
cached outside the repository.

### Controlled conditions: synthetic sequences

Seven rendered sequences, each isolating one condition that breaks threshold
tracking, with a dark tool on a bright background. That is the regime the
threshold methods were designed for, and the appearance model is chosen by
hand, so these numbers show how each method responds to a condition when its
premise holds. They say nothing about real surgery, as the tables above show.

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

## Out of scope

The project ends at the question above. These were not attempted, and each
would be a separate piece of work:

* **Device performance.** There are no recordings from the physical trainer
  in this repository. Errors in millimetres would need camera calibration
  and a second view; pixel error from one camera is not a physical distance.
  The no-go-zone electronics (firmware and schematic) are not here either.
* **A validated assessment.** How `K-03` and `K-08` are computed is
  provisional, no confidence is defined for them, no threshold is set, and
  no faculty rater has checked the output. Nothing here should be used to
  grade a resident.
* **A skill study with enough surgeons.** Fifteen are too few to establish
  that time in view tracks skill.
* **Phase and out-of-body detection.** Procedure time is the whole
  recording, and the phase is taken from the dataset.
* **A precise tip.** On the phantom the detector places the derived tip
  within 10 px on a fifth of frames, on seen and unseen surgeons alike.
  Whether that is short training or an inconsistent target was not
  separated. It did not stop the grading metrics from matching the
  annotations'.
* **Carrying over between surgeries.** Going from three to five training
  surgeries of EndoVis'15 did not improve where the detector looks in an
  unseen one.
* **Run-to-run spread and tuned filters.** Every configuration was run with
  one seed, and the Kalman noise parameters are starting values, not fitted.

## Licence

The code is under the [MIT licence](LICENSE).

The clip [docs/tracker_phantom.gif](docs/tracker_phantom.gif) is not. It is
adapted from the pituitary phantom dataset of Das et al. (2024) and is
licensed CC BY-NC-SA 4.0, as that dataset is; attribution and the changes
made are in [docs/NOTICE.md](docs/NOTICE.md). It is made by
`scripts/make_demo.py` from the dataset and the cached tracks.

## Tests

```bash
pytest
```

The learned-detector tests need PyTorch and are skipped without it. CI runs
the suite twice: without PyTorch on Python 3.10 and 3.12, and with a CPU
build of PyTorch so that the learned-detector tests run too.

## Short YouTube Demo
The original tool-tracking algorithm, outside the device:
<https://youtube.com/shorts/aZmWDemw04g?feature=shared>
