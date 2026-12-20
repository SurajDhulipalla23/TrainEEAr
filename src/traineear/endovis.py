"""Adapter for the EndoVis'15 rigid-instrument tracking data.

The data is real laparoscopic colorectal surgery: one directory per surgery
(``OP1`` ...), each with ``Raw/img_<n>_raw.png`` frames at 640x480 and
``Instruments_<OP>.csv`` giving, for about one frame per second and for each
instrument with a visible shaft::

    <image name>, centre_x, centre_y, axis_x, axis_y [, centre_x, centre_y, axis_x, axis_y]

The annotated point is where the instrument axis crosses the border between
shaft and manipulator, i.e. the end of the shaft, not the tip of the jaws.

Download ``Tracking_Rigid_Training.zip`` from the EndoVis'15 instrument
sub-challenge data page and pass the extracted ``Training`` directory. The
data ships without a licence statement, so it is not redistributed here.

Reference: Bodenstedt et al., "Comparative evaluation of instrument
segmentation and tracking methods in minimally invasive surgery", 2018.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from .session import Label, Session, read_image_sequence

FPS = 25.0  # about 1,125 frames per 45-second sequence
_FRAME = re.compile(r"img_(\d+)_raw\.png$")


def _frame_number(name: str) -> int:
    match = _FRAME.search(name)
    if match is None:
        raise ValueError(f"unexpected EndoVis frame name {name!r}")
    return int(match.group(1))


def read_annotations(csv_path: Path | str) -> list[tuple[int, list[tuple[float, float]]]]:
    """Rows of an ``Instruments_<OP>.csv`` as (frame number, shaft-end points).

    A row with no instrument (no shaft visible) has an empty list of points.
    """
    rows = []
    with open(csv_path, newline="") as f:
        for row in csv.reader(f):
            if not row:
                continue
            values = [float(v) for v in row[1:] if v.strip()]
            if len(values) % 4:
                raise ValueError(f"{csv_path}: malformed row for {row[0]}")
            centres = [(values[i], values[i + 1]) for i in range(0, len(values), 4)]
            rows.append((_frame_number(row[0]), centres))
    return rows


def _read_labels(csv_path: Path, position: dict[int, int]) -> dict[int, Label]:
    """Labels keyed by position in the frame sequence.

    A row with no instrument carries no usable target and is left unlabelled,
    so that frame is not scored.
    """
    labels: dict[int, Label] = {}
    for number, centres in read_annotations(csv_path):
        if not centres:
            continue
        index = position[number]
        (x, y), others = centres[0], tuple(centres[1:])
        labels[index] = Label(index, True, x, y, others=others)
    return labels


def load_surgery(directory: Path | str) -> Session:
    """One surgery directory (``OP1`` ...) as a :class:`Session`."""
    directory = Path(directory)
    frames = sorted((directory / "Raw").glob("img_*_raw.png"), key=lambda p: _frame_number(p.name))
    if not frames:
        raise FileNotFoundError(f"no Raw/img_*_raw.png frames in {directory}")
    position = {_frame_number(p.name): i for i, p in enumerate(frames)}
    csv_path = directory / f"Instruments_{directory.name}.csv"
    return Session(
        name=f"endovis15-{directory.name}",
        frames=lambda: read_image_sequence(frames, FPS),
        labels=_read_labels(csv_path, position),
        meta={
            "dataset": "EndoVis'15 rigid instrument tracking, training set",
            "target": "end of shaft (shaft/manipulator border on the instrument axis)",
            "fps": FPS,
        },
    )


def load_endovis15_rigid(root: Path | str) -> list[Session]:
    """Every surgery under the extracted ``Training`` directory."""
    root = Path(root)
    surgeries = sorted(d for d in root.iterdir() if d.is_dir() and (d / "Raw").is_dir())
    if not surgeries:
        raise FileNotFoundError(f"no surgery directories with Raw/ frames under {root}")
    return [load_surgery(d) for d in surgeries]


def threshold_diagnostics(directory: Path | str, v_max: int = 50) -> dict:
    """How well "the tool is the dark region" holds for one surgery.

    Uses the reference class masks (shaft = 160, manipulator = 70) of the
    annotated frames and returns two averages over those frames:

    ``shaft_dark``         share of shaft pixels that the dark threshold keeps
    ``dark_on_instrument`` share of thresholded pixels that lie on an instrument
    """
    import cv2
    import numpy as np

    from .detect import dark_mask

    directory = Path(directory)
    shaft_dark, dark_on_instrument = [], []
    for mask_path in sorted((directory / "Masks").glob("img_*_class.png")):
        raw_path = directory / "Raw" / mask_path.name.replace("_class.png", "_raw.png")
        classes = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        image = cv2.imread(str(raw_path), cv2.IMREAD_COLOR)
        if classes is None or image is None:
            raise FileNotFoundError(f"cannot read {mask_path} or {raw_path}")
        dark = dark_mask(image, v_max) > 0
        shaft, instrument = classes == 160, classes > 0
        if shaft.any():
            shaft_dark.append((dark & shaft).sum() / shaft.sum())
        if dark.any():
            dark_on_instrument.append((dark & instrument).sum() / dark.sum())
    return {
        "frames": len(shaft_dark),
        "shaft_dark": float(np.mean(shaft_dark)) if shaft_dark else None,
        "dark_on_instrument": float(np.mean(dark_on_instrument)) if dark_on_instrument else None,
    }


def main(argv: list[str] | None = None) -> int:
    """Print the threshold diagnostics for every surgery under a Training directory."""
    import argparse

    parser = argparse.ArgumentParser(prog="python -m traineear.endovis", description=main.__doc__)
    parser.add_argument("root", help="the extracted Training directory")
    args = parser.parse_args(argv)
    print("| Surgery | Shaft pixels kept by the dark threshold | Thresholded pixels on an instrument |")
    print("|---|---|---|")
    for d in sorted(p for p in Path(args.root).iterdir() if (p / "Masks").is_dir()):
        s = threshold_diagnostics(d)
        print(f"| {d.name} | {100 * s['shaft_dark']:.0f}% | {100 * s['dark_on_instrument']:.0f}% |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
