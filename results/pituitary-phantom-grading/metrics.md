# K-03 and K-08 from a tracker: agreement with annotations, and skill

15 cases, 5 of them experts. Provisional metric definitions (see `traineear.grading`). Not a validated assessment; no result is a pass or fail.

- Each case is tracked by a model that was not trained on its surgeon.
- `annotated frames`: the tracker's output on the frames that are annotated (one every 1 s). `every frame tracked`: one every 0.2 s.
- Phase: nasal, as given by the dataset. No phase is detected.

## Agreement with the annotations

### `learned, annotated frames`

| Metric | Cases | Spearman with annotation | Median relative difference | Median tracker / annotation |
|---|---|---|---|---|
| K-03 ratio | 15 | 0.97 (0.86 to 1.00) | 6% (1% to 12%) | 0.95 |
| K-08 path length | 15 | 0.96 (0.78 to 1.00) | 8% (5% to 17%) | 0.94 |
| K-08 speed | 15 | 0.92 (0.66 to 1.00) | 8% (3% to 13%) | 0.93 |
| K-08 smoothness (jerk) | 15 | 0.92 (0.67 to 0.99) | 8% (4% to 14%) | 0.93 |

### `learned+kf, annotated frames`

| Metric | Cases | Spearman with annotation | Median relative difference | Median tracker / annotation |
|---|---|---|---|---|
| K-03 ratio | 15 | 0.97 (0.86 to 1.00) | 16% (7% to 20%) | 0.84 |
| K-08 path length | 15 | 0.95 (0.76 to 1.00) | 38% (19% to 51%) | 1.38 |
| K-08 speed | 15 | 0.83 (0.50 to 0.97) | 13% (10% to 22%) | 1.13 |
| K-08 smoothness (jerk) | 15 | 0.84 (0.49 to 0.99) | 16% (9% to 32%) | 1.16 |

## Experts against novices, and skill score

### `annotation`

| Metric | Cases | Median, experts | Median, novices | AUC (expert higher) | p | Spearman with skill score | p |
|---|---|---|---|---|---|---|---|
| K-03 ratio | 15 | 1.578 | 2.237 | 0.24 (0.00 to 0.60) | 0.129 | -0.50 (-0.91 to 0.09) | 0.060 |
| K-08 path length | 15 | 30.230 | 34.216 | 0.52 (0.16 to 0.86) | 0.953 | 0.19 (-0.41 to 0.76) | 0.485 |
| K-08 speed | 15 | 0.128 | 0.115 | 0.60 (0.22 to 0.94) | 0.594 | 0.04 (-0.58 to 0.58) | 0.892 |
| K-08 smoothness (jerk) | 15 | 0.355 | 0.332 | 0.64 (0.26 to 0.96) | 0.440 | 0.13 (-0.49 to 0.63) | 0.634 |

### `learned, annotated frames`

| Metric | Cases | Median, experts | Median, novices | AUC (expert higher) | p | Spearman with skill score | p |
|---|---|---|---|---|---|---|---|
| K-03 ratio | 15 | 1.498 | 1.997 | 0.22 (0.00 to 0.54) | 0.099 | -0.58 (-0.91 to -0.01) | 0.027 |
| K-08 path length | 15 | 28.379 | 34.930 | 0.52 (0.18 to 0.86) | 0.953 | 0.17 (-0.41 to 0.68) | 0.548 |
| K-08 speed | 15 | 0.128 | 0.113 | 0.56 (0.24 to 0.90) | 0.768 | 0.06 (-0.50 to 0.56) | 0.827 |
| K-08 smoothness (jerk) | 15 | 0.348 | 0.313 | 0.60 (0.26 to 0.90) | 0.594 | 0.07 (-0.48 to 0.55) | 0.792 |

### `learned, every frame tracked`

| Metric | Cases | Median, experts | Median, novices | AUC (expert higher) | p | Spearman with skill score | p |
|---|---|---|---|---|---|---|---|
| K-03 ratio | 15 | 1.497 | 2.017 | 0.20 (0.00 to 0.48) | 0.075 | -0.60 (-0.90 to -0.04) | 0.022 |
| K-08 path length | 15 | 77.113 | 90.666 | 0.54 (0.20 to 0.86) | 0.859 | 0.24 (-0.34 to 0.75) | 0.387 |
| K-08 speed | 15 | 0.321 | 0.284 | 0.62 (0.28 to 0.92) | 0.513 | 0.18 (-0.38 to 0.63) | 0.521 |
| K-08 smoothness (jerk) | 15 | 19.632 | 15.459 | 0.70 (0.36 to 1.00) | 0.254 | 0.45 (-0.07 to 0.78) | 0.094 |

### `learned+kf, annotated frames`

| Metric | Cases | Median, experts | Median, novices | AUC (expert higher) | p | Spearman with skill score | p |
|---|---|---|---|---|---|---|---|
| K-03 ratio | 15 | 1.349 | 1.762 | 0.22 (0.00 to 0.56) | 0.099 | -0.51 (-0.92 to 0.08) | 0.054 |
| K-08 path length | 15 | 35.390 | 45.832 | 0.48 (0.10 to 0.84) | 0.953 | 0.11 (-0.48 to 0.68) | 0.681 |
| K-08 speed | 15 | 0.145 | 0.139 | 0.60 (0.26 to 0.90) | 0.594 | 0.09 (-0.46 to 0.58) | 0.741 |
| K-08 smoothness (jerk) | 15 | 0.403 | 0.382 | 0.60 (0.26 to 0.90) | 0.594 | 0.08 (-0.45 to 0.54) | 0.770 |

### `learned+kf, every frame tracked`

| Metric | Cases | Median, experts | Median, novices | AUC (expert higher) | p | Spearman with skill score | p |
|---|---|---|---|---|---|---|---|
| K-03 ratio | 15 | 1.358 | 1.770 | 0.26 (0.00 to 0.60) | 0.165 | -0.49 (-0.90 to 0.12) | 0.063 |
| K-08 path length | 15 | 101.747 | 127.336 | 0.50 (0.10 to 0.84) | 1.000 | 0.08 (-0.52 to 0.65) | 0.770 |
| K-08 speed | 15 | 0.355 | 0.349 | 0.62 (0.28 to 0.92) | 0.513 | 0.07 (-0.52 to 0.58) | 0.796 |
| K-08 smoothness (jerk) | 15 | 21.615 | 21.108 | 0.60 (0.24 to 0.92) | 0.594 | 0.13 (-0.44 to 0.62) | 0.629 |

## Definitions

- **AUC (expert higher)**: chance that a random expert has a higher value than a random novice. 0.5 is no separation; 0 and 1 are perfect separation.
- **p**: two-sided permutation test (exact over every relabelling for AUC, Monte Carlo for Spearman). Not corrected for the number of metrics.
- **Median relative difference**: median over cases of |tracker − annotation| / annotation.
- **Intervals** in brackets: 95% bootstrap percentile intervals over cases (10,000 resamples; experts and novices resampled separately for AUC). With this few cases they are approximate and tend to be too narrow.
