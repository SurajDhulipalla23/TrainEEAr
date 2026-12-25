"""Assessment criteria K-03 and K-08, computed from an instrument track.

The criterion IDs and their wording come from an eTSA resident assessment
checklist (a draft, not a validated instrument)::

    K-03  Ratio of procedure time to instrument-visible time
    K-08  Instrument motion: path length, speed, smoothness per phase

The checklist does not say how to compute them, and neither does the paper it
cites for K-03. The operational definitions here are PROVISIONAL and each is
an open question for faculty:

* Procedure time is the whole recording, including time with the endoscope
  outside the phantom.
* K-03 is sampled frames divided by frames with an instrument in view.
* Path length is the tip's movement summed over consecutive samples that both
  have a tip. A gap in the track adds nothing.
* Speed is path length divided by the time over which it was measured.
* Smoothness is the mean magnitude of jerk (the third difference of
  position) over runs of at least four consecutive tips. Lower is smoother.
* Distances are in widths of the endoscope view, because the view's size in
  pixels differs between recordings.

Nothing here decides pass or fail. A result is reported as "needs review"
unless faculty have set a minimum confidence for its criterion in
``thresholds.yaml`` and the result meets it; no confidence is defined for
these criteria yet, so every result needs review.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable

import numpy as np

SPEC_VERSION = "0.1"
K03 = "K-03"
K08 = "K-08"
CRITERIA = (K03, K08)
NEEDS_REVIEW = "needs review"
REPORTED = "reported"

# Two samples are consecutive if they are no further apart than this many
# nominal sampling steps (tolerance for rounding in the timestamps).
_CONSECUTIVE = 1.5


@dataclass(frozen=True)
class Track:
    """What a tracker, or an annotator, saw at each sampled frame of one case."""

    case: str
    frame: np.ndarray  # (n,) frame numbers in the recording, increasing
    t: np.ndarray  # (n,) seconds
    visible: np.ndarray  # (n,) bool: an instrument is in view
    xy: np.ndarray  # (n, 2) tip position in pixels, nan where there is none
    view_px: float  # width of the endoscope view in pixels
    step_s: float  # nominal time between samples
    phase: str = "nasal"

    def __post_init__(self) -> None:
        n = len(self.frame)
        if not (len(self.t) == len(self.visible) == n and self.xy.shape == (n, 2)):
            raise ValueError("track arrays must have one entry per sampled frame")
        if n > 1 and np.any(np.diff(self.frame) <= 0):
            raise ValueError("track frames must be increasing")
        if self.view_px <= 0 or self.step_s <= 0:
            raise ValueError("view width and sampling step must be positive")

    @property
    def has_tip(self) -> np.ndarray:
        return ~np.isnan(self.xy).any(axis=1)

    def at_frames(self, frames: Iterable[int], step_s: float) -> "Track":
        """The same track at a subset of its frames, e.g. the annotated ones."""
        keep = np.isin(self.frame, np.fromiter(frames, dtype=np.int64))
        return replace(
            self,
            frame=self.frame[keep],
            t=self.t[keep],
            visible=self.visible[keep],
            xy=self.xy[keep],
            step_s=step_s,
        )


def make_track(
    case: str,
    frames,
    times,
    points,
    view_px: float,
    step_s: float,
    visible=None,
    phase: str = "nasal",
) -> Track:
    """Build a track from per-frame points (``None`` where there is no tip).

    ``visible`` defaults to "has a tip"; pass it where an instrument can be in
    view without a tip position.
    """
    xy = np.array(
        [(np.nan, np.nan) if p is None else (float(p[0]), float(p[1])) for p in points],
        dtype=float,
    ).reshape(-1, 2)
    seen = ~np.isnan(xy).any(axis=1) if visible is None else np.asarray(visible, dtype=bool)
    return Track(
        case,
        np.asarray(frames, dtype=np.int64),
        np.asarray(times, dtype=float),
        seen,
        xy,
        float(view_px),
        float(step_s),
        phase,
    )


# ------------------------------------------------------------------ criteria


def k03(track: Track) -> float | None:
    """K-03: procedure time over instrument-visible time (1 = always in view).

    ``None`` if no instrument is ever in view, where the ratio is undefined.
    """
    visible = int(track.visible.sum())
    return len(track.frame) / visible if visible else None


def _consecutive(track: Track) -> np.ndarray:
    """For each sample but the last: it and the next are consecutive and both have a tip."""
    if len(track.frame) < 2:
        return np.zeros(0, dtype=bool)
    close = np.diff(track.t) <= _CONSECUTIVE * track.step_s
    tip = track.has_tip
    return close & tip[:-1] & tip[1:]


def k08(track: Track) -> dict:
    """K-08 for the track's phase: path length, speed and smoothness.

    Path length is in view widths, speed in view widths per second, and
    smoothness is the mean jerk magnitude in view widths per second cubed.
    A value is ``None`` where the track is too broken to measure it.
    """
    xy = track.xy / track.view_px
    joined = _consecutive(track)
    steps = np.hypot(*(xy[1:] - xy[:-1]).T)[joined] if joined.any() else np.zeros(0)
    measured_s = float(np.diff(track.t)[joined].sum()) if joined.any() else 0.0
    path = float(steps.sum())

    # Jerk needs four tips in a row: three consecutive joined steps.
    jerks = []
    for i in range(len(joined) - 2):
        if joined[i] and joined[i + 1] and joined[i + 2]:
            third = xy[i + 3] - 3 * xy[i + 2] + 3 * xy[i + 1] - xy[i]
            jerks.append(float(np.hypot(*third)) / track.step_s**3)

    return {
        "path_length_view_widths": path if joined.any() else None,
        "speed_view_widths_per_s": path / measured_s if measured_s > 0 else None,
        "smoothness_mean_jerk_view_widths_per_s3": float(np.mean(jerks)) if jerks else None,
        "measured_s": measured_s,
    }


def visible_intervals(track: Track) -> list[tuple[float, float]]:
    """Spans of time (start, end in seconds) with an instrument in view."""
    spans: list[tuple[float, float]] = []
    start = last = None
    for t, seen in zip(track.t, track.visible):
        if seen and start is not None and t - last <= _CONSECUTIVE * track.step_s:
            last = t
        else:
            if start is not None:
                spans.append((float(start), float(last + track.step_s)))
            start, last = (t, t) if seen else (None, None)
    if start is not None:
        spans.append((float(start), float(last + track.step_s)))
    return spans


# ---------------------------------------------------------------- thresholds


def load_thresholds(path: Path | str | None) -> dict[str, dict]:
    """Faculty-set thresholds by criterion ID. Unset values are ``None``.

    Thresholds are never defaulted in code: a criterion that is missing from
    the file, or has no value there, has no threshold.
    """
    if path is None:
        return {}
    import yaml

    loaded = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{path}: expected a mapping of criterion ID to thresholds")
    return {str(k): dict(v or {}) for k, v in loaded.items()}


def status_of(confidence: float | None, thresholds: dict[str, dict], criterion: str) -> str:
    """"needs review" unless a faculty-set minimum confidence exists and is met."""
    minimum = thresholds.get(criterion, {}).get("min_confidence")
    if confidence is None or minimum is None or confidence < float(minimum):
        return NEEDS_REVIEW
    return REPORTED


# ------------------------------------------------------------------- output


def case_result(
    track: Track,
    thresholds: dict[str, dict] | None = None,
    method: str = "auto",
    confidence: dict[str, float | None] | None = None,
) -> dict:
    """One case in the checklist's output format.

    ``status`` is an addition to that format: it carries "needs review". A
    result never carries pass or fail.
    """
    thresholds = thresholds or {}
    confidence = confidence or {}
    spans = visible_intervals(track)
    evidence = [
        {"source": "ENDO", "start_s": round(a, 3), "end_s": round(b, 3)} for a, b in spans
    ]
    motion = k08(track)
    values = {K03: k03(track), K08: {track.phase: motion}}
    return {
        "case_id": track.case,
        "spec_version": SPEC_VERSION,
        "results": [
            {
                "id": criterion,
                "value": values[criterion],
                "method": method,
                "confidence": confidence.get(criterion),
                "status": status_of(confidence.get(criterion), thresholds, criterion),
                "evidence": evidence,
                "reviewed_by_human": False,
            }
            for criterion in CRITERIA
        ],
    }


def metrics_of(track: Track) -> dict[str, float | None]:
    """The four numbers compared between sources, keyed by a short name."""
    motion = k08(track)
    return {
        "K-03 ratio": k03(track),
        "K-08 path length": motion["path_length_view_widths"],
        "K-08 speed": motion["speed_view_widths_per_s"],
        "K-08 smoothness (jerk)": motion["smoothness_mean_jerk_view_widths_per_s3"],
    }


METRICS = ("K-03 ratio", "K-08 path length", "K-08 speed", "K-08 smoothness (jerk)")


# ------------------------------------------------------------------ storage

_FIELDS = ["frame", "t", "visible", "x", "y"]


def save_track(path: Path | str, track: Track) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["# case", track.case, "view_px", track.view_px, "step_s", track.step_s])
        writer.writerow(_FIELDS)
        for frame, t, seen, (x, y) in zip(track.frame, track.t, track.visible, track.xy):
            tip = ("", "") if np.isnan(x) else (f"{x:.3f}", f"{y:.3f}")
            writer.writerow([int(frame), f"{t:.4f}", int(seen), *tip])


def load_track(path: Path | str) -> Track:
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    head = rows[0]
    if head[0] != "# case" or rows[1] != _FIELDS:
        raise ValueError(f"{path}: not a saved track")
    body = rows[2:]
    return make_track(
        head[1],
        [int(r[0]) for r in body],
        [float(r[1]) for r in body],
        [None if r[3] == "" else (float(r[3]), float(r[4])) for r in body],
        view_px=float(head[3]),
        step_s=float(head[5]),
        visible=[r[2] == "1" for r in body],
    )


# ------------------------------------------- tracks from the phantom dataset


def annotation_track(recording) -> Track:
    """The reference track of a pituitary phantom recording, one sample per second.

    An instrument counts as in view wherever an outline is annotated. The tip
    is the one derived from the outline (see :mod:`traineear.pituitary`);
    where a frame has two instruments, the tip nearer the previous one is
    followed.
    """
    import cv2

    cap = cv2.VideoCapture(str(recording.path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    view = recording.view()
    targets = {f: tips for f, tips in recording.targets(view).items() if f < n_frames}

    points, visible, previous = [], [], None
    for tips in targets.values():
        visible.append(tips is None or len(tips) > 0)
        if not tips:
            points.append(None)
            continue
        if previous is None:
            tip = tips[0]
        else:
            tip = min(tips, key=lambda p: np.hypot(p[0] - previous[0], p[1] - previous[1]))
        points.append(tip)
        previous = tip
    frames = list(targets)
    step = float(np.median(np.diff(frames))) / fps if len(frames) > 1 else 1.0
    return make_track(
        recording.name,
        frames,
        [f / fps for f in frames],
        points,
        view_px=view[2] - view[0],
        step_s=step,
        visible=visible,
    )


def tracker_tracks(recording, checkpoint, stride: int = 5) -> dict[str, Track]:
    """Tracks of ``learned`` and ``learned+kf`` on every ``stride``-th frame.

    ``checkpoint`` must be a model that was not trained on this recording's
    surgeon. The detector runs once per frame and feeds both filters.
    """
    from .filters import ConstantVelocityKalman, NoFilter
    from .learned import LearnedDetector

    detector = LearnedDetector(checkpoint)
    filters = {"learned": NoFilter(), "learned+kf": ConstantVelocityKalman()}
    view = recording.view()
    frames, times = [], []
    points: dict[str, list] = {name: [] for name in filters}
    previous_t = None
    for frame in recording.frames(view, stride):
        dt = 0.0 if previous_t is None else frame.t - previous_t
        previous_t = frame.t
        detection = detector(frame.image)
        filters["learned+kf"].set_bounds(frame.image.shape[1], frame.image.shape[0])
        frames.append(frame.index)
        times.append(frame.t)
        for name, filt in filters.items():
            points[name].append(filt.step(detection, dt))
    step = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
    return {
        name: make_track(recording.name, frames, times, pts, view[2] - view[0], step)
        for name, pts in points.items()
    }
