"""Write an evaluation to disk: results.json, results.md and error-curve figures."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np

from .evaluate import GROUPS, Evaluation

# Categorical series colours, assigned to methods in a fixed order.
_SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
_TEXT = "#191919"
_TEXT_SECONDARY = "#666666"
_GRID = "#e6e6e6"

_SYNTHETIC_NOTE = (
    "Synthetic sequences. These numbers show how each method responds to a "
    "condition; they are not performance on the device."
)


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{100 * v:.1f}%"


def _px(v: float | None) -> str:
    return "–" if v is None else f"{v:.1f}"


def _ms(v: float | None) -> str:
    return "–" if v is None else f"{v:.2f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _overall_table(overall: dict[str, dict], tol: float) -> str:
    header = [
        "Method",
        "Detection rate",
        "False outputs (tool absent)",
        f"Accuracy @ {tol:g} px",
        "Median error (px)",
        "P95 error (px)",
        "Median error, occluded (px)",
        "Jitter (px)",
        "Latency (ms)",
    ]
    rows = [
        [
            f"`{m}`",
            _pct(s["detection_rate"]),
            _pct(s["false_output_rate"]),
            _pct(s["accuracy"]),
            _px(s["err_median"]),
            _px(s["err_p95"]),
            _px(s["err_median_occluded"]),
            _px(s["jitter_px"]),
            _ms(s["latency_ms_mean"]),
        ]
        for m, s in overall.items()
    ]
    return _table(header, rows)


def _session_table(ev: Evaluation, names: list[str], per_session: dict) -> str:
    header = ["Session", "Frames (present / occluded / absent)"] + [f"`{m}`" for m in ev.methods]
    rows = []
    for name in names:
        first = per_session[name][ev.methods[0]]
        counts = f"{first['n_present']} / {first['n_occluded']} / {first['n_absent']}"
        rows.append([name, counts] + [_pct(per_session[name][m]["accuracy"]) for m in ev.methods])
    return _table(header, rows)


def to_markdown(ev: Evaluation) -> str:
    per_session = ev.per_session()
    tol = ev.tolerance_px
    parts = ["# Tooltip tracking evaluation", ""]
    for group in GROUPS:
        names = ev.session_names(group)
        if not names:
            continue
        title = "Recorded sessions" if group == "recorded" else "Synthetic sessions"
        parts += [f"## {title}", ""]
        if group == "synthetic":
            parts += [_SYNTHETIC_NOTE, ""]
        parts += [
            f"Pooled over {len(names)} session(s).",
            "",
            _overall_table(ev.overall(group), tol),
            "",
            f"![Error curve](error_curve_{group}.png)",
            "",
            f"Accuracy @ {tol:g} px by session:",
            "",
            _session_table(ev, names, per_session),
            "",
        ]
    parts += [
        "## Definitions",
        "",
        "- **Detection rate**: share of frames with the tip in view where the method gave an output.",
        "- **False outputs**: share of frames with the tip out of view where the method still gave an output.",
        f"- **Accuracy @ {tol:g} px**: share of frames with the tip in view where the output is within "
        f"{tol:g} px of ground truth. A missing output counts as a failure.",
        "- **Error**: distance to ground truth in pixels, over frames that have an output.",
        "- **Jitter**: median frame-to-frame change of the error vector, i.e. typical output noise that is not tool motion.",
        "- **Latency**: detector plus filter time per frame on the machine that ran the evaluation "
        f"({platform.machine()}, {platform.system()}), excluding video decoding.",
        "",
    ]
    return "\n".join(parts)


def to_json(ev: Evaluation) -> dict:
    return {
        "tolerance_px": ev.tolerance_px,
        "methods": ev.methods,
        "machine": f"{platform.machine()} {platform.system()}",
        "sessions": {
            s.name: {"group": "synthetic" if s.meta.get("synthetic") else "recorded", **s.meta}
            for s in ev.sessions
        },
        "overall": {g: ev.overall(g) for g in GROUPS if ev.session_names(g)},
        "per_session": ev.per_session(),
    }


def plot_error_curve(ev: Evaluation, group: str, path: Path, max_px: float = 50.0) -> None:
    """Share of in-view frames whose output is within x px, per method.

    A missing output never falls within tolerance, so each curve levels off at
    the method's detection rate: one figure shows both accuracy and misses.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = set(ev.session_names(group))
    thresholds = np.linspace(0.0, max_px, 201)

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    for i, method in enumerate(ev.methods):
        present = [r for r in ev.records[method] if r.session in names and r.label.visible]
        if not present:
            continue
        errors = np.array([r.error if r.pred is not None else np.inf for r in present])
        share = (errors[None, :] <= thresholds[:, None]).mean(axis=1)
        ax.plot(thresholds, 100 * share, color=_SERIES[i % len(_SERIES)], linewidth=2, label=method)

    ax.axvline(ev.tolerance_px, color=_TEXT_SECONDARY, linewidth=1, linestyle=(0, (3, 3)))
    ax.annotate(
        f"{ev.tolerance_px:g} px tolerance",
        (ev.tolerance_px, 2),
        xytext=(5, 0),
        textcoords="offset points",
        color=_TEXT_SECONDARY,
        fontsize=9,
    )
    ax.set_xlim(0, max_px)
    ax.set_ylim(0, 101)
    ax.set_xlabel("Error tolerance (px)", color=_TEXT_SECONDARY)
    ax.set_ylabel("Frames within tolerance (%)", color=_TEXT_SECONDARY)
    label = "synthetic sequences, not device data" if group == "synthetic" else "recorded sessions"
    ax.set_title(
        f"Tooltip error by method ({label})", color=_TEXT, fontsize=11, loc="left", pad=10
    )
    ax.grid(color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_GRID)
    ax.tick_params(colors=_TEXT_SECONDARY, length=0)
    legend = ax.legend(frameon=False, loc="lower right", fontsize=9)
    for text in legend.get_texts():
        text.set_color(_TEXT)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def write_report(ev: Evaluation, out_dir: Path | str) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(to_json(ev), indent=2) + "\n")
    (out_dir / "results.md").write_text(to_markdown(ev))
    for group in GROUPS:
        if ev.session_names(group):
            plot_error_curve(ev, group, out_dir / f"error_curve_{group}.png")
    return out_dir
