"""Frames, ground-truth labels and labelled sessions.

A session on disk is a directory holding::

    video.mp4     the recording (any container OpenCV can read; first match of video.*)
    labels.csv    ground truth, one row per labelled frame
    meta.json     optional: {"px_per_mm": float, "synthetic": bool, "description": str}

``labels.csv`` has the columns ``frame,visible,occluded,x,y``. ``visible`` is 0
when the tooltip is out of view (x and y empty). ``occluded`` is 1 when the tip
is in view but hidden, with x and y the annotator's best estimate. Frames
without a row are unlabelled and are not scored.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

import cv2
import numpy as np

LABELS_FILE = "labels.csv"
META_FILE = "meta.json"
_LABEL_FIELDS = ["frame", "visible", "occluded", "x", "y"]


@dataclass(frozen=True)
class Frame:
    index: int
    t: float  # seconds
    image: np.ndarray  # BGR, uint8


@dataclass(frozen=True)
class Label:
    frame: int
    visible: bool
    x: float | None = None
    y: float | None = None
    occluded: bool = False
    # Further valid targets in the same frame (a second instrument). A tracker
    # that reports one point is scored against the nearest target. In-memory
    # only: labels.csv holds one point per frame.
    others: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        if self.visible and (self.x is None or self.y is None):
            raise ValueError(f"frame {self.frame}: a visible label needs x and y")
        if self.others and not self.visible:
            raise ValueError(f"frame {self.frame}: only a visible label can have other targets")

    @property
    def targets(self) -> tuple[tuple[float, float], ...]:
        """Every valid target point in this frame (empty if the tip is out of view)."""
        return ((self.x, self.y), *self.others) if self.visible else ()


def save_labels(path: Path | str, labels: Iterable[Label]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_LABEL_FIELDS)
        writer.writeheader()
        for lab in sorted(labels, key=lambda l: l.frame):
            if lab.others:
                raise ValueError(f"frame {lab.frame}: labels.csv cannot hold several targets")
            writer.writerow(
                {
                    "frame": lab.frame,
                    "visible": int(lab.visible),
                    "occluded": int(lab.occluded),
                    "x": "" if lab.x is None else f"{lab.x:.2f}",
                    "y": "" if lab.y is None else f"{lab.y:.2f}",
                }
            )


def load_labels(path: Path | str) -> dict[int, Label]:
    labels: dict[int, Label] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            visible = bool(int(row["visible"]))
            lab = Label(
                frame=int(row["frame"]),
                visible=visible,
                x=float(row["x"]) if visible else None,
                y=float(row["y"]) if visible else None,
                occluded=visible and bool(int(row.get("occluded") or 0)),
            )
            labels[lab.frame] = lab
    return labels


def read_video(path: Path | str) -> Iterator[Frame]:
    """Yield frames of a video file with timestamps from its frame rate."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    try:
        index = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            yield Frame(index, index / fps, image)
            index += 1
    finally:
        cap.release()


def read_image_sequence(paths: Sequence[Path | str], fps: float) -> Iterator[Frame]:
    """Yield frames from image files, in the order given, ``1 / fps`` apart."""
    for index, path in enumerate(paths):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"cannot read image {path}")
        yield Frame(index, index / fps, image)


def read_camera(device: int = 0) -> Iterator[Frame]:
    """Yield live frames from a camera with wall-clock timestamps."""
    cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open camera {device}")
    try:
        index = 0
        t0 = time.monotonic()
        while True:
            ok, image = cap.read()
            if not ok:
                break
            yield Frame(index, time.monotonic() - t0, image)
            index += 1
    finally:
        cap.release()


@dataclass
class Session:
    """A recording with ground truth. ``frames`` returns a fresh iterator each call."""

    name: str
    frames: Callable[[], Iterator[Frame]]
    labels: dict[int, Label]
    meta: dict = field(default_factory=dict)


def find_video(directory: Path) -> Path:
    videos = sorted(p for p in directory.glob("video.*") if p.is_file())
    if not videos:
        raise FileNotFoundError(f"no video.* file in {directory}")
    return videos[0]


def load_session(directory: Path | str, name: str | None = None) -> Session:
    directory = Path(directory)
    video = find_video(directory)
    meta_path = directory / META_FILE
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return Session(
        name=name or directory.name,
        frames=lambda: read_video(video),
        labels=load_labels(directory / LABELS_FILE),
        meta=meta,
    )


def discover_sessions(root: Path | str) -> list[Session]:
    """Load every directory under ``root`` (or ``root`` itself) that has labels."""
    root = Path(root)
    dirs = sorted({p.parent for p in root.rglob(LABELS_FILE)})
    sessions = []
    for d in dirs:
        name = str(d.relative_to(root)) if d != root else d.name
        sessions.append(load_session(d, name))
    return sessions


def write_session(
    directory: Path | str,
    frames: Iterable[Frame],
    labels: Iterable[Label],
    fps: float,
    meta: dict | None = None,
) -> Path:
    """Write frames and labels to ``directory`` in the on-disk session layout."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    writer = None
    try:
        for frame in frames:
            if writer is None:
                h, w = frame.image.shape[:2]
                writer = cv2.VideoWriter(
                    str(directory / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
                )
                if not writer.isOpened():
                    raise RuntimeError("OpenCV could not open an mp4v video writer")
            writer.write(frame.image)
    finally:
        if writer is not None:
            writer.release()
    save_labels(directory / LABELS_FILE, labels)
    (directory / META_FILE).write_text(json.dumps(meta or {}, indent=2) + "\n")
    return directory
