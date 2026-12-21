# Tooltip tracking evaluation

## Recorded sessions

Pooled over 4 session(s).

| Method | Detection rate | False outputs (tool absent) | Accuracy @ 10 px | Median error (px) | P95 error (px) | Median error, occluded (px) | Jitter (px) | Latency (ms) |
|---|---|---|---|---|---|---|---|---|
| `topmost` | 100.0% | – | 0.0% | 433.1 | 621.9 | – | – | 0.71 |
| `topmost+legacy-kf` | 100.0% | – | 0.0% | 432.0 | 625.3 | – | – | 0.58 |
| `topmost+kf` | 100.0% | – | 0.0% | 433.1 | 621.9 | – | – | 0.62 |
| `shaft` | 63.3% | – | 1.7% | 289.7 | 530.4 | – | – | 1.70 |
| `shaft+kf` | 66.1% | – | 1.7% | 289.5 | 556.4 | – | – | 1.66 |
| `learned` | 18.9% | – | 7.8% | 13.4 | 34.6 | – | – | 31.35 |
| `learned+kf` | 40.0% | – | 8.9% | 30.0 | 202.7 | – | – | 28.54 |

![Error curve](error_curve_recorded.png)

Accuracy @ 10 px by session:

| Session | Frames (present / occluded / absent) | `topmost` | `topmost+legacy-kf` | `topmost+kf` | `shaft` | `shaft+kf` | `learned` | `learned+kf` |
|---|---|---|---|---|---|---|---|---|
| endovis15-OP1 | 45 / 0 / 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| endovis15-OP2 | 45 / 0 / 0 | 0.0% | 0.0% | 0.0% | 6.7% | 6.7% | 0.0% | 0.0% |
| endovis15-OP3 | 45 / 0 / 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 22.2% | 24.4% |
| endovis15-OP4 | 45 / 0 / 0 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 8.9% | 11.1% |

## Definitions

- **Detection rate**: share of frames with the tip in view where the method gave an output.
- **False outputs**: share of frames with the tip out of view where the method still gave an output.
- **Accuracy @ 10 px**: share of frames with the tip in view where the output is within 10 px of ground truth. A missing output counts as a failure.
- **Error**: distance to ground truth in pixels, over frames that have an output.
- **Jitter**: median frame-to-frame change of the error vector, i.e. typical output noise that is not tool motion.
- **Latency**: detector plus filter time per frame on the machine that ran the evaluation (arm64, Darwin), excluding video decoding.
