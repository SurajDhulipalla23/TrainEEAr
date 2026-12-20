"""Tracking metrics computed from per-frame records.

Every metric is defined over labelled frames only. "Present" means the label
says the tip is in view (occluded or not); "absent" means it is out of view.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .session import Label

Point = tuple[float, float]


@dataclass(frozen=True)
class Record:
    """One tracker output on one labelled frame."""

    session: str
    frame: int
    label: Label
    pred: Point | None
    latency_ms: float

    @property
    def error_vec(self) -> np.ndarray | None:
        if self.pred is None or not self.label.visible:
            return None
        offsets = np.asarray(self.pred, dtype=float) - np.asarray(self.label.targets, dtype=float)
        # With several targets in the frame, score against the nearest one.
        return offsets[np.argmin((offsets**2).sum(axis=1))]

    @property
    def error(self) -> float | None:
        v = self.error_vec
        return None if v is None else float(np.hypot(*v))


def _stat(values: list[float], fn) -> float | None:
    return float(fn(values)) if values else None


def summarize(records: list[Record], tolerance_px: float = 10.0) -> dict:
    """Aggregate metrics for one method over a list of records.

    Keys (``None`` where a metric is undefined for these records):

    ``detection_rate``   outputs on present frames / present frames
    ``false_output_rate`` outputs on absent frames / absent frames
    ``accuracy``         present frames with error <= ``tolerance_px`` / present
                         frames; a missing output counts as a failure, so this
                         one number penalises both misses and bad estimates
    ``err_*``            error in px over present frames that have an output
    ``err_median_occluded`` the same, restricted to occluded frames
    ``jitter_px``        median frame-to-frame change of the error vector over
                         consecutive frames: typical output noise that is not
                         tool motion (the median ignores occasional jumps,
                         which the error percentiles capture)
    ``latency_ms_*``     processing time per frame (detector and filter only)
    """
    present = [r for r in records if r.label.visible]
    absent = [r for r in records if not r.label.visible]
    errors = [r.error for r in present if r.pred is not None]
    occluded_errors = [r.error for r in present if r.label.occluded and r.pred is not None]

    by_key = {(r.session, r.frame): r for r in present if r.pred is not None}
    deltas = []
    for (sess, frame), r in by_key.items():
        prev = by_key.get((sess, frame - 1))
        if prev is not None:
            deltas.append(float(np.linalg.norm(r.error_vec - prev.error_vec)))

    latencies = [r.latency_ms for r in records]
    return {
        "n_labelled": len(records),
        "n_present": len(present),
        "n_occluded": sum(r.label.occluded for r in present),
        "n_absent": len(absent),
        "tolerance_px": tolerance_px,
        "detection_rate": len(errors) / len(present) if present else None,
        "false_output_rate": (
            sum(r.pred is not None for r in absent) / len(absent) if absent else None
        ),
        "accuracy": (
            sum(e <= tolerance_px for e in errors) / len(present) if present else None
        ),
        "err_mean": _stat(errors, np.mean),
        "err_median": _stat(errors, np.median),
        "err_p95": _stat(errors, lambda v: np.percentile(v, 95)),
        "err_median_occluded": _stat(occluded_errors, np.median),
        "jitter_px": _stat(deltas, np.median),
        "latency_ms_mean": _stat(latencies, np.mean),
        "latency_ms_p95": _stat(latencies, lambda v: np.percentile(v, 95)),
    }
