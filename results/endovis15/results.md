# Tooltip tracking evaluation

## Recorded sessions

Pooled over 10 session(s).

| Method | Detection rate | False outputs (tool absent) | Accuracy @ 10 px | Median error (px) | P95 error (px) | Median error, occluded (px) | Jitter (px) | Latency (ms) |
|---|---|---|---|---|---|---|---|---|
| `topmost` | 100.0% | – | 0.0% | 413.2 | 617.7 | – | – | 0.74 |
| `topmost+legacy-kf` | 100.0% | – | 0.0% | 412.4 | 620.1 | – | – | 0.67 |
| `topmost+kf` | 100.0% | – | 0.0% | 414.6 | 617.7 | – | – | 0.71 |
| `shaft` | 57.3% | – | 1.1% | 339.7 | 530.2 | – | – | 1.63 |
| `shaft+kf` | 65.4% | – | 1.1% | 322.7 | 532.1 | – | – | 1.60 |
| `learned` | 30.1% | – | 17.4% | 8.2 | 24.2 | – | – | 19.91 |
| `learned+kf` | 49.7% | – | 15.4% | 16.2 | 211.2 | – | – | 19.89 |

![Error curve](error_curve_recorded.png)

Accuracy @ 10 px by session:

| Session | Frames (present / occluded / absent) | `topmost` | `topmost+legacy-kf` | `topmost+kf` | `shaft` | `shaft+kf` | `learned` | `learned+kf` |
|---|---|---|---|---|---|---|---|---|
| endovis15-OP1 | 45 / 0 / 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 46.7% | 46.7% |
| endovis15-OP2 | 45 / 0 / 0 | 0.0% | 0.0% | 0.0% | 6.7% | 6.7% | 4.4% | 4.4% |
| endovis15-OP3 | 45 / 0 / 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 26.7% | 17.8% |
| endovis15-OP4 | 45 / 0 / 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 33.3% | 28.9% |
| endovis15-OP1-test | 15 / 0 / 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 20.0% | 20.0% |
| endovis15-OP2-test | 15 / 0 / 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 6.7% | 6.7% |
| endovis15-OP3-test | 13 / 0 / 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 15.4% | 15.4% |
| endovis15-OP4-test | 15 / 0 / 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 6.7% | 6.7% |
| endovis15-OP5-test | 59 / 0 / 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 8.5% | 6.8% |
| endovis15-OP6-test | 59 / 0 / 0 | 0.0% | 0.0% | 0.0% | 1.7% | 1.7% | 0.0% | 0.0% |

## Definitions

- **Detection rate**: share of frames with the tip in view where the method gave an output.
- **False outputs**: share of frames with the tip out of view where the method still gave an output.
- **Accuracy @ 10 px**: share of frames with the tip in view where the output is within 10 px of ground truth. A missing output counts as a failure.
- **Error**: distance to ground truth in pixels, over frames that have an output.
- **Jitter**: median frame-to-frame change of the error vector, i.e. typical output noise that is not tool motion.
- **Latency**: detector plus filter time per frame on the machine that ran the evaluation (arm64, Darwin), excluding video decoding.
