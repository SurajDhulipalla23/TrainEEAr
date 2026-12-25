"""Adapter for the pituitary phantom dataset of Das et al. (2024).

Fifteen videos of the nasal phase of the endoscopic transsphenoidal approach,
each performed by a different surgeon on a bench-top phantom, 1280x720 at
25 frames per second. The download directory holds::

    <n>.mp4            one video per surgeon
    annotations.csv    one row per instrument per annotated frame (one frame per second)
    mosats.csv         expertise and modified OSATS scores per video

``annotations.csv`` gives each instrument as an outline polygon in coordinates
normalised to the frame, or marks the frame ``no_instrument_visible`` or
``out_of_patient``.

The dataset does not label instrument tips. The target used here is DERIVED
from each outline: the vertex farthest from where the outline meets the edge
of the endoscope view (see :func:`derive_tip`), i.e. the far end of the
visible part of the instrument. It is a definition, not ground truth, and a
frame whose outline gives no such point is not scored.

Frames are cropped to the bounding box of the circular endoscope view, so
every method sees the view and not the black surround.

Data: https://doi.org/10.5522/04/26511049 (CC BY-NC-SA 4.0), not
redistributed here apart from one ten-second clip (see docs/NOTICE.md). Reference: Das et al., "Automated surgical skill
assessment in endoscopic pituitary surgery using real-time instrument tracking
on a high-fidelity bench-top phantom", 2024, arXiv:2409.17025.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .session import Frame, Label, Session

ANNOTATIONS_FILE = "annotations.csv"
SCORES_FILE = "mosats.csv"
OUT_OF_PATIENT = "out_of_patient"
NO_INSTRUMENT = "no_instrument_visible"
INSTRUMENT = "instrument"
FOLDS = 5

_SEPARATE = 60.0  # degrees between entry vertices that count as separate places
_POINT = re.compile(r"\(x=\s*([-0-9.eE]+)\s*,\s*y=\s*([-0-9.eE]+)\s*\)")

Box = tuple[int, int, int, int]  # x0, y0, x1, y1 (exclusive) in frame pixels


@dataclass(frozen=True)
class Outline:
    instrument: str  # class name, "unknown" where the file leaves it blank
    polygon: np.ndarray  # (n, 2) vertices, normalised to the full frame


@dataclass(frozen=True)
class Annotation:
    frame: int  # frame number in the video
    status: str  # INSTRUMENT, NO_INSTRUMENT or OUT_OF_PATIENT
    outlines: tuple[Outline, ...] = ()


def read_annotations(csv_path: Path | str) -> dict[int, list[Annotation]]:
    """Annotations by video number, each list sorted by frame.

    Blank rows are skipped. A row with an outline but no class name is kept
    as an instrument of class ``unknown``.
    """
    csv.field_size_limit(10**9)
    frames: dict[int, dict[int, list]] = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if not (row.get("int_video") or "").strip():
                continue
            video, frame = int(row["int_video"]), int(row["int_frame"])
            name = (row.get("str_instrument") or "").strip()
            points = _POINT.findall(row.get("ls_flt_coordinates") or "")
            entry = frames.setdefault(video, {}).setdefault(frame, [None, []])
            if len(points) >= 3:
                polygon = np.array(points, dtype=float)
                is_status = name in (OUT_OF_PATIENT, NO_INSTRUMENT)
                entry[1].append(Outline("unknown" if not name or is_status else name, polygon))
            elif name in (OUT_OF_PATIENT, NO_INSTRUMENT):
                entry[0] = name
    result: dict[int, list[Annotation]] = {}
    for video, by_frame in sorted(frames.items()):
        result[video] = []
        for frame, (status, outlines) in sorted(by_frame.items()):
            if outlines:
                result[video].append(Annotation(frame, INSTRUMENT, tuple(outlines)))
            elif status is not None:
                result[video].append(Annotation(frame, status))
    return result


def read_scores(csv_path: Path | str) -> dict[int, dict]:
    """Per video: ``experience`` (novice or expert) and the integer mOSATS columns."""
    scores = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if not (row.get("video") or "").strip():
                continue
            entry = {"experience": row["experience"].strip()}
            entry.update({k: int(v) for k, v in row.items() if k not in ("video", "experience")})
            scores[int(row["video"])] = entry
    return scores


def assign_folds(scores: dict[int, dict], folds: int = FOLDS) -> dict[int, str]:
    """Split the videos into folds, balanced for experience.

    Experts and novices are each dealt round-robin in video order, so every
    fold gets its share of both. One video is one surgeon, so a fold never
    shares a surgeon with another.
    """
    folds = min(folds, len(scores))
    assignment = {}
    for level in sorted({s["experience"] for s in scores.values()}):
        videos = sorted(v for v, s in scores.items() if s["experience"] == level)
        for i, video in enumerate(videos):
            assignment[video] = f"fold{1 + i % folds}"
    return assignment


def find_view(video_path: Path | str, samples: int = 48, dark: int = 16) -> Box:
    """Bounding box of the endoscope view: the part of the frame that is not black surround.

    The view can change size within a video, so the box covers every pixel
    that is lit in a fair share of the sampled frames.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {video_path}")
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        lit = []
        for index in np.linspace(0, max(count - 1, 0), samples).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, image = cap.read()
            if ok:
                lit.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) > dark)
    finally:
        cap.release()
    if not lit:
        raise ValueError(f"no frames could be read from {video_path}")
    often = (np.mean(lit, axis=0) > 0.2).astype(np.uint8)
    contours, _ = cv2.findContours(often, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        h, w = often.shape
        return (0, 0, w, h)
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    return (x, y, x + w, y + h)


def view_hull(image: np.ndarray, dark: int = 16) -> np.ndarray | None:
    """Convex hull of the lit endoscope view in one frame, or ``None`` if the frame is dark."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    contours, _ = cv2.findContours(
        (gray > dark).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.05 * gray.size:
        return None
    return cv2.convexHull(largest)


def derive_tip(polygon: np.ndarray, hull: np.ndarray | None, margin: float = 0.04):
    """The tip implied by an instrument outline, or ``None`` if it implies none.

    ``polygon`` and ``hull`` (from :func:`view_hull` on the same frame) are in
    the same pixel coordinates. Vertices within ``margin`` of the view's width
    of its edge are where the instrument enters the view. The tip is the
    remaining vertex farthest from the middle of the entry vertices.

    Returns ``None`` when the outline never reaches the edge of the view
    (nothing says which end is the tip), when it reaches it in two places far
    apart (the instrument crosses the view and its tip is outside), or when
    every vertex is at the edge.
    """
    if hull is None:
        return None
    tol = margin * cv2.boundingRect(hull)[2]
    inside_by = np.array(
        [cv2.pointPolygonTest(hull, (float(x), float(y)), True) for x, y in polygon]
    )
    entry = inside_by <= tol
    if not entry.any() or entry.all():
        return None
    # Count the separate places where the outline meets the edge: entry
    # vertices more than ``_SEPARATE`` degrees apart, seen from the middle of
    # the view, belong to different places. A ragged outline along one stretch
    # of the edge is still one place.
    moments = cv2.moments(hull)
    centre = np.array([moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]])
    angles = np.sort(np.degrees(np.arctan2(*(polygon[entry] - centre).T[::-1])))
    gaps = np.diff(np.append(angles, angles[0] + 360.0))
    if int(np.sum(gaps > _SEPARATE)) > 1:
        return None
    inside = polygon[~entry]
    distances = np.hypot(*(inside - polygon[entry].mean(axis=0)).T)
    x, y = inside[int(np.argmax(distances))]
    return float(x), float(y)


_VIEWS: dict[str, Box] = {}  # view box per video file, filled on first use
_TARGETS: dict[tuple, dict] = {}  # derived tips per (video file, view), filled on first use


@dataclass(frozen=True)
class Recording:
    """One surgeon's video with its annotations."""

    name: str  # session name
    video: int
    path: Path
    annotations: tuple[Annotation, ...]
    experience: str
    scores: dict
    fold: str  # recordings in one fold are held out together

    def view(self) -> Box:
        key = str(self.path)
        if key not in _VIEWS:
            _VIEWS[key] = find_view(self.path)
        return _VIEWS[key]

    def outlines_px(self, annotation: Annotation, view: Box, frame_size: tuple[int, int]):
        """Each outline of an annotation as (class, polygon in cropped-view pixels)."""
        fw, fh = frame_size
        offset = np.array([view[0], view[1]], dtype=float)
        return [
            (o.instrument, o.polygon * np.array([fw, fh], dtype=float) - offset)
            for o in annotation.outlines
        ]

    def frame_size(self) -> tuple[int, int]:
        cap = cv2.VideoCapture(str(self.path))
        try:
            return (
                int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            )
        finally:
            cap.release()

    def targets(self, view: Box | None = None) -> dict[int, list[tuple[float, float]] | None]:
        """Per annotated frame: derived tips, ``[]`` if no instrument is in view,
        or ``None`` if an instrument is in view but no outline implies a tip.

        Needs one pass over the video, because where an outline meets the edge
        of the view is read from the frame itself.
        """
        view = view or self.view()
        key = (str(self.path), view)
        if key in _TARGETS:
            return _TARGETS[key]
        frame_size = self.frame_size()
        with_outline = {a.frame: a for a in self.annotations if a.status == INSTRUMENT}
        result: dict[int, list[tuple[float, float]] | None] = {
            a.frame: [] for a in self.annotations if a.status != INSTRUMENT
        }
        for frame in self.frames(view, stride=0, keep=with_outline):
            hull = view_hull(frame.image)
            tips = [
                tip
                for _, polygon in self.outlines_px(with_outline[frame.index], view, frame_size)
                if (tip := derive_tip(polygon, hull)) is not None
            ]
            result[frame.index] = tips or None
        for frame in with_outline:  # annotated beyond the end of the video
            result.setdefault(frame, None)
        _TARGETS[key] = dict(sorted(result.items()))
        return _TARGETS[key]

    def frames(self, view: Box | None = None, stride: int = 1, keep=()) -> Iterator[Frame]:
        """Frames cropped to the view, every ``stride``-th one plus any in ``keep``
        (``stride`` 0: only those in ``keep``).

        ``Frame.index`` is the frame number in the video and ``Frame.t`` its
        time, so skipped frames show up as longer time steps.
        """
        x0, y0, x1, y1 = view or self.view()
        keep = set(keep)
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video {self.path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        try:
            index = 0
            while cap.grab():
                if (stride and index % stride == 0) or index in keep:
                    ok, image = cap.retrieve()
                    if not ok:
                        break
                    yield Frame(index, index / fps, np.ascontiguousarray(image[y0:y1, x0:x1]))
                index += 1
        finally:
            cap.release()

    def training_frames(self, scale: float, canvas: int):
        """Annotated frames for training, as (image, class mask, tips).

        Each cropped frame is resized by ``scale`` and placed at the top left
        of a black ``canvas`` x ``canvas`` image, so frames of every video
        share one size at one scale. The mask is 1 inside an instrument
        outline. Tips are in the resized image's pixels. Frames where an
        instrument is in view but no outline implies a tip are left out.
        """
        view = self.view()
        targets = self.targets(view)
        frame_size = self.frame_size()
        by_frame = {a.frame: a for a in self.annotations}
        wanted = [frame for frame, tips in targets.items() if tips is not None]
        for frame in self.frames(view, stride=0, keep=wanted):
            h, w = frame.image.shape[:2]
            size = (round(w * scale), round(h * scale))
            if max(size) > canvas:
                raise ValueError(f"{self.name}: a {size} frame does not fit a {canvas} px canvas")
            image = np.zeros((canvas, canvas, 3), np.uint8)
            image[: size[1], : size[0]] = cv2.resize(frame.image, size, interpolation=cv2.INTER_AREA)
            classes = np.zeros((canvas, canvas), np.uint8)
            for _, polygon in self.outlines_px(by_frame[frame.index], view, frame_size):
                cv2.fillPoly(classes, [np.round((polygon + 0.5) * scale - 0.5).astype(np.int32)], 1)
            tips = tuple(
                ((x + 0.5) * scale - 0.5, (y + 0.5) * scale - 0.5) for x, y in targets[frame.index]
            )
            yield image, classes, tips

    def session(self, stride: int = 5) -> Session:
        """A session whose trackers see every ``stride``-th frame (5 frames per second by default)."""
        view = self.view()
        labels = {}
        unscored = 0
        for frame, tips in self.targets(view).items():
            if tips is None:
                unscored += 1
            elif tips:
                (x, y), others = tips[0], tuple(tips[1:])
                labels[frame] = Label(frame, True, x, y, others=others)
            else:
                labels[frame] = Label(frame, False)
        keep = tuple(labels)
        return Session(
            name=self.name,
            frames=lambda: self.frames(view, stride, keep),
            labels=labels,
            meta={
                "dataset": "Pituitary phantom (Das et al. 2024)",
                "video": self.video,
                "experience": self.experience,
                "held_out_group": self.fold,
                "target": "tip derived from the instrument outline",
                "unscored_instrument_frames": unscored,
                "view": list(view),
                "stride": stride,
            },
        )


def find_recordings(root: Path | str, folds: int = FOLDS) -> list[Recording]:
    """Every video under ``root`` that has annotations and scores."""
    root = Path(root)
    annotations = read_annotations(root / ANNOTATIONS_FILE)
    scores = read_scores(root / SCORES_FILE)
    assignment = assign_folds(scores, folds)
    recordings = []
    for video in sorted(annotations):
        path = root / f"{video}.mp4"
        if not path.exists() or video not in scores:
            continue
        recordings.append(
            Recording(
                name=f"pituitary-{video:02d}",
                video=video,
                path=path,
                annotations=tuple(annotations[video]),
                experience=scores[video]["experience"],
                scores=scores[video],
                fold=assignment[video],
            )
        )
    if not recordings:
        raise FileNotFoundError(f"no <n>.mp4 videos with annotations and scores under {root}")
    return recordings
