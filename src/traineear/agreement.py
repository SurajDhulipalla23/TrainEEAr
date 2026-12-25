"""Do a tracker's K-03 and K-08 values agree with the annotations', and do they
separate experts from novices?

Two questions, asked per metric across cases:

* Agreement: the tracker's value against the value from the reference
  annotations, both computed on the same sampled frames.
* Skill: how well the metric separates experts from novices, and how it
  relates to the total skill score.

With a handful of cases these are feasibility checks. The tests are exact or
Monte Carlo permutation tests, two-sided, and are not corrected for the
number of metrics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

from .grading import METRICS

REFERENCE = "annotation"

_UNITS = {
    "K-03 ratio": "procedure time / visible time",
    "K-08 path length": "view widths",
    "K-08 speed": "view widths per second",
    "K-08 smoothness (jerk)": "view widths per second cubed",
}
_SERIES = ["#257de0", "#f47230"]
_TEXT = "#191919"
_TEXT_SECONDARY = "#666666"
_GRID = "#e6e6e6"


@dataclass
class Case:
    name: str
    experience: str  # "expert" or "novice"
    score: float  # total skill score (mOSATS)
    # source -> metric -> value. Sources: REFERENCE and one or more trackers.
    metrics: dict[str, dict[str, float | None]] = field(default_factory=dict)


# -------------------------------------------------------------------- stats


def ranks(values) -> np.ndarray:
    """Ranks from 1, ties sharing their mean rank."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values))
    out[order] = np.arange(1, len(values) + 1)
    for v in np.unique(values):
        tied = values == v
        out[tied] = out[tied].mean()
    return out


def spearman(a, b) -> float | None:
    """Spearman rank correlation; ``None`` if either side is constant or n < 3."""
    if len(a) < 3:
        return None
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def spearman_p(a, b, draws: int = 100_000, seed: int = 0) -> float | None:
    """Two-sided Monte Carlo permutation p-value for :func:`spearman`."""
    observed = spearman(a, b)
    if observed is None:
        return None
    ra, rb = ranks(a), ranks(b)
    ra = (ra - ra.mean()) / ra.std()
    rb = (rb - rb.mean()) / rb.std()
    rng = np.random.default_rng(seed)
    shuffled = rng.permuted(np.tile(rb, (draws, 1)), axis=1)
    rhos = shuffled @ ra / len(ra)
    extreme = int(np.sum(np.abs(rhos) >= abs(observed) - 1e-12))
    return (extreme + 1) / (draws + 1)


def auc(positive, negative) -> float | None:
    """Chance that a positive case has the higher value (ties count half)."""
    positive, negative = np.asarray(positive, float), np.asarray(negative, float)
    if len(positive) == 0 or len(negative) == 0:
        return None
    greater = (positive[:, None] > negative[None, :]).sum()
    equal = (positive[:, None] == negative[None, :]).sum()
    return float((greater + 0.5 * equal) / (len(positive) * len(negative)))


def auc_p(positive, negative, limit: int = 500_000, seed: int = 0) -> float | None:
    """Two-sided permutation p-value for :func:`auc`: how often a relabelling
    of the cases separates the groups at least as well.

    Exact (every relabelling) when there are at most ``limit`` of them,
    otherwise Monte Carlo with ``limit`` draws.
    """
    observed = auc(positive, negative)
    if observed is None:
        return None
    values = np.concatenate([np.asarray(positive, float), np.asarray(negative, float)])
    n, k = len(values), len(positive)
    target = abs(observed - 0.5) - 1e-12

    def extreme(index) -> bool:
        chosen = np.zeros(n, dtype=bool)
        chosen[list(index)] = True
        return abs(auc(values[chosen], values[~chosen]) - 0.5) >= target

    if comb(n, k) <= limit:
        hits = sum(extreme(index) for index in combinations(range(n), k))
        return hits / comb(n, k)
    rng = np.random.default_rng(seed)
    hits = sum(extreme(rng.choice(n, k, replace=False)) for _ in range(limit))
    return (hits + 1) / (limit + 1)


# ----------------------------------------------------------------- analysis


def _pairs(cases: list[Case], source: str, metric: str, other: str):
    """Values of ``metric`` from two sources, over cases where both exist."""
    rows = [
        (c.metrics[source].get(metric), c.metrics[other].get(metric))
        for c in cases
        if source in c.metrics and other in c.metrics
    ]
    rows = [(a, b) for a, b in rows if a is not None and b is not None]
    return np.array([a for a, _ in rows], float), np.array([b for _, b in rows], float)


def agreement(cases: list[Case], source: str, metric: str) -> dict:
    """A tracker's values of one metric against the reference's."""
    tracked, reference = _pairs(cases, source, metric, REFERENCE)
    if len(tracked) == 0:
        return {"cases": 0}
    relative = np.abs(tracked - reference) / np.abs(reference)
    return {
        "cases": len(tracked),
        "spearman": spearman(tracked, reference),
        "median_relative_difference": float(np.median(relative)),
        "median_ratio": float(np.median(tracked / reference)),
    }


def skill(cases: list[Case], source: str, metric: str) -> dict:
    """How one metric from one source relates to expertise and skill score."""
    rows = [
        (c.metrics[source].get(metric), c.experience, c.score)
        for c in cases
        if source in c.metrics
    ]
    rows = [r for r in rows if r[0] is not None]
    values = np.array([r[0] for r in rows], float)
    expert = np.array([r[1] == "expert" for r in rows], bool)
    scores = np.array([r[2] for r in rows], float)
    return {
        "cases": len(rows),
        "experts": int(expert.sum()),
        "median_expert": float(np.median(values[expert])) if expert.any() else None,
        "median_novice": float(np.median(values[~expert])) if (~expert).any() else None,
        "auc_expert_higher": auc(values[expert], values[~expert]),
        "auc_p": auc_p(values[expert], values[~expert]),
        "spearman_with_score": spearman(values, scores),
        "spearman_p": spearman_p(values, scores),
    }


def analyse(cases: list[Case], compare: list[str] | None = None) -> dict:
    """``compare`` names the sources whose values are set against the reference's
    (default: every other source). Leave out a source sampled at another rate:
    path length and jerk depend on the sampling rate.
    """
    sources = [s for s in dict.fromkeys(s for c in cases for s in c.metrics)]
    trackers = [s for s in sources if s != REFERENCE] if compare is None else list(compare)
    return {
        "cases": len(cases),
        "experts": sum(c.experience == "expert" for c in cases),
        "metrics": list(METRICS),
        "sources": sources,
        "agreement": {s: {m: agreement(cases, s, m) for m in METRICS} for s in trackers},
        "skill": {s: {m: skill(cases, s, m) for m in METRICS} for s in sources},
        "per_case": {
            c.name: {"experience": c.experience, "score": c.score, **c.metrics} for c in cases
        },
    }


# ------------------------------------------------------------------- report


def _num(v: float | None, digits: int = 2) -> str:
    return "–" if v is None else f"{v:.{digits}f}"


def _p(v: float | None) -> str:
    if v is None:
        return "–"
    return "< 0.001" if v < 0.001 else f"{v:.3f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def to_markdown(result: dict, notes: list[str] | None = None) -> str:
    out = [
        "# K-03 and K-08 from a tracker: agreement with annotations, and skill",
        "",
        f"{result['cases']} cases, {result['experts']} of them experts. Provisional metric "
        "definitions (see `traineear.grading`). Not a validated assessment; no result is a "
        "pass or fail.",
        "",
    ]
    out += [f"- {n}" for n in notes or []]
    out += ["", "## Agreement with the annotations", ""]
    for source, by_metric in result["agreement"].items():
        rows = [
            [
                m,
                str(a["cases"]),
                _num(a.get("spearman")),
                f"{100 * a['median_relative_difference']:.0f}%" if a["cases"] else "–",
                _num(a.get("median_ratio")),
            ]
            for m, a in by_metric.items()
        ]
        out += [
            f"### `{source}`",
            "",
            _table(
                [
                    "Metric",
                    "Cases",
                    "Spearman with annotation",
                    "Median relative difference",
                    "Median tracker / annotation",
                ],
                rows,
            ),
            "",
        ]
    out += ["## Experts against novices, and skill score", ""]
    for source, by_metric in result["skill"].items():
        rows = [
            [
                m,
                str(s["cases"]),
                _num(s["median_expert"], 3),
                _num(s["median_novice"], 3),
                _num(s["auc_expert_higher"]),
                _p(s["auc_p"]),
                _num(s["spearman_with_score"]),
                _p(s["spearman_p"]),
            ]
            for m, s in by_metric.items()
        ]
        out += [
            f"### `{source}`",
            "",
            _table(
                [
                    "Metric",
                    "Cases",
                    "Median, experts",
                    "Median, novices",
                    "AUC (expert higher)",
                    "p",
                    "Spearman with skill score",
                    "p",
                ],
                rows,
            ),
            "",
        ]
    out += [
        "## Definitions",
        "",
        "- **AUC (expert higher)**: chance that a random expert has a higher value than a "
        "random novice. 0.5 is no separation; 0 and 1 are perfect separation.",
        "- **p**: two-sided permutation test (exact over every relabelling for AUC, "
        "Monte Carlo for Spearman). Not corrected for the number of metrics.",
        "- **Median relative difference**: median over cases of |tracker − annotation| / annotation.",
        "",
    ]
    return "\n".join(out)


def plot_agreement(cases: list[Case], source: str, path: Path) -> None:
    """One panel per metric: the tracker's value against the annotation's, per case."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(METRICS), figsize=(3.1 * len(METRICS), 3.5), dpi=150)
    for ax, metric in zip(np.atleast_1d(axes), METRICS):
        low, high = np.inf, -np.inf
        for colour, level in zip(_SERIES, ("expert", "novice")):
            group = [c for c in cases if c.experience == level]
            tracked, reference = _pairs(group, source, metric, REFERENCE)
            if len(tracked) == 0:
                continue
            ax.scatter(
                reference, tracked, s=34, color=colour, edgecolor="white", linewidth=1,
                label=level, zorder=3,
            )  # fmt: skip
            low = min(low, tracked.min(), reference.min())
            high = max(high, tracked.max(), reference.max())
        if np.isfinite(low):
            pad = 0.06 * (high - low or 1.0)
            ax.plot(
                [low - pad, high + pad], [low - pad, high + pad],
                color=_TEXT_SECONDARY, linewidth=1, linestyle=(0, (3, 3)), zorder=2,
            )  # fmt: skip
            ax.set_xlim(low - pad, high + pad)
            ax.set_ylim(low - pad, high + pad)
        ax.set_title(metric, color=_TEXT, fontsize=10, loc="left", pad=8)
        unit = _UNITS.get(metric)
        ax.set_xlabel(
            f"From annotations ({unit})" if unit else "From annotations",
            color=_TEXT_SECONDARY,
            fontsize=8,
        )
        ax.grid(color=_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(_GRID)
        ax.tick_params(colors=_TEXT_SECONDARY, length=0, labelsize=8)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel(f"From the tracker ({source})", color=_TEXT_SECONDARY, fontsize=9)
    legend = first.legend(frameon=False, loc="upper left", fontsize=9, handletextpad=0.2)
    for text in legend.get_texts():
        text.set_color(_TEXT)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def write_report(
    cases: list[Case],
    out_dir: Path | str,
    figure_source: str,
    notes: list[str] | None = None,
    compare: list[str] | None = None,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = analyse(cases, compare)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    (out_dir / "metrics.md").write_text(to_markdown(result, notes))
    if any(figure_source in c.metrics for c in cases):
        plot_agreement(cases, figure_source, out_dir / "agreement.png")
    return result
