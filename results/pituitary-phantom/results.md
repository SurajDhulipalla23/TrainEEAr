# Tooltip tracking evaluation

## Recorded sessions

Pooled over 15 session(s).

| Method | Detection rate | False outputs (tool absent) | Accuracy @ 10 px | Median error (px) | P95 error (px) | Median error, occluded (px) | Jitter (px) | Latency (ms) |
|---|---|---|---|---|---|---|---|---|
| `topmost` | 100.0% | 99.9% | 0.0% | 430.4 | 623.0 | – | – | 2.34 |
| `topmost+legacy-kf` | 100.0% | 99.9% | 0.0% | 426.8 | 621.0 | – | – | 2.35 |
| `topmost+kf` | 100.0% | 99.9% | 0.0% | 431.1 | 624.3 | – | – | 2.42 |
| `shaft` | 16.4% | 12.4% | 0.0% | 463.7 | 714.8 | – | – | 4.26 |
| `shaft+kf` | 20.5% | 15.1% | 0.0% | 435.6 | 707.7 | – | – | 4.29 |
| `learned` | 92.4% | 12.8% | 19.4% | 21.5 | 127.1 | – | – | 27.91 |
| `learned+kf` | 97.2% | 21.6% | 19.1% | 23.2 | 205.7 | – | – | 27.07 |

![Error curve](error_curve_recorded.png)

Accuracy @ 10 px by session:

| Session | Frames (present / occluded / absent) | `topmost` | `topmost+legacy-kf` | `topmost+kf` | `shaft` | `shaft+kf` | `learned` | `learned+kf` |
|---|---|---|---|---|---|---|---|---|
| pituitary-01 | 451 / 0 / 334 | 0.0% | 0.0% | 0.0% | 0.2% | 0.2% | 22.0% | 21.7% |
| pituitary-02 | 602 / 0 / 746 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 18.1% | 17.3% |
| pituitary-03 | 237 / 0 / 138 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 19.0% | 18.6% |
| pituitary-04 | 218 / 0 / 323 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 16.1% | 16.1% |
| pituitary-05 | 353 / 0 / 132 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 31.2% | 31.2% |
| pituitary-06 | 388 / 0 / 225 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 17.5% | 17.0% |
| pituitary-07 | 183 / 0 / 609 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 27.3% | 27.3% |
| pituitary-08 | 268 / 0 / 364 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 19.0% | 19.4% |
| pituitary-09 | 165 / 0 / 214 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 15.8% | 15.2% |
| pituitary-10 | 409 / 0 / 272 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 24.9% | 24.9% |
| pituitary-11 | 410 / 0 / 322 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 17.6% | 17.6% |
| pituitary-12 | 322 / 0 / 305 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 24.8% | 24.5% |
| pituitary-13 | 281 / 0 / 939 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 16.0% | 15.3% |
| pituitary-14 | 282 / 0 / 363 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 20.9% | 20.6% |
| pituitary-15 | 543 / 0 / 538 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 7.9% | 6.8% |

## Definitions

- **Detection rate**: share of frames with the tip in view where the method gave an output.
- **False outputs**: share of frames with the tip out of view where the method still gave an output.
- **Accuracy @ 10 px**: share of frames with the tip in view where the output is within 10 px of ground truth. A missing output counts as a failure.
- **Error**: distance to ground truth in pixels, over frames that have an output.
- **Jitter**: median frame-to-frame change of the error vector, i.e. typical output noise that is not tool motion.
- **Latency**: detector plus filter time per frame on the machine that ran the evaluation (arm64, Darwin), excluding video decoding.
