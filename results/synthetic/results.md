# Tooltip tracking evaluation

## Synthetic sessions

Synthetic sequences. These numbers show how each method responds to a condition; they are not performance on the device.

Pooled over 7 session(s).

| Method | Detection rate | False outputs (tool absent) | Accuracy @ 10 px | Median error (px) | P95 error (px) | Median error, occluded (px) | Jitter (px) | Latency (ms) |
|---|---|---|---|---|---|---|---|---|
| `topmost` | 100.0% | 53.6% | 38.9% | 31.9 | 439.5 | 179.1 | 1.8 | 1.83 |
| `topmost+legacy-kf` | 100.0% | 53.6% | 38.3% | 31.9 | 438.4 | 178.5 | 2.3 | 1.44 |
| `topmost+kf` | 100.0% | 53.6% | 39.1% | 30.1 | 434.2 | 169.1 | 2.1 | 1.48 |
| `shaft` | 98.5% | 0.0% | 82.0% | 0.9 | 117.7 | 52.9 | 0.6 | 3.50 |
| `shaft+kf` | 99.7% | 2.7% | 83.2% | 1.2 | 75.7 | 47.5 | 1.4 | 3.72 |

![Error curve](error_curve_synthetic.png)

Accuracy @ 10 px by session:

| Session | Frames (present / occluded / absent) | `topmost` | `topmost+legacy-kf` | `topmost+kf` | `shaft` | `shaft+kf` |
|---|---|---|---|---|---|---|
| clean-bottom | 300 / 0 / 0 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| clean-side | 300 / 0 / 0 | 0.0% | 1.7% | 0.3% | 100.0% | 100.0% |
| shadows | 300 / 0 / 0 | 0.0% | 0.0% | 0.0% | 81.3% | 84.0% |
| occlusion | 300 / 40 / 0 | 66.3% | 62.7% | 68.0% | 75.0% | 79.3% |
| withdraw | 249 / 0 / 51 | 100.0% | 99.6% | 100.0% | 97.6% | 98.8% |
| glare | 300 / 0 / 0 | 9.0% | 7.0% | 8.3% | 77.3% | 76.7% |
| combined | 241 / 31 / 59 | 0.0% | 0.0% | 0.0% | 36.1% | 36.9% |

## Definitions

- **Detection rate**: share of frames with the tip in view where the method gave an output.
- **False outputs**: share of frames with the tip out of view where the method still gave an output.
- **Accuracy @ 10 px**: share of frames with the tip in view where the output is within 10 px of ground truth. A missing output counts as a failure.
- **Error**: distance to ground truth in pixels, over frames that have an output.
- **Jitter**: median frame-to-frame change of the error vector, i.e. typical output noise that is not tool motion.
- **Latency**: detector plus filter time per frame on the machine that ran the evaluation (arm64, Darwin), excluding video decoding.
