"""Render a short clip of the learned tracker on a phantom video it never saw.

The clip is chosen by rule, not by eye:

* the video is the one whose `learned` accuracy is the median of the fifteen
  (from the committed results), so it is typical and not the best case;
* the clip is the first window of the given length in which every annotated
  second has an instrument with a derived tip.

The tracker's points are read from the cached tracks that `traineear grade`
wrote, so the clip shows exactly the outputs that were scored: five per
second, from a model trained without this surgeon.

The frames come from the pituitary phantom dataset of Das et al. (2024),
which is licensed CC BY-NC-SA 4.0. The clip is an adaptation of that
dataset and carries the same licence, not this repository's.

    python scripts/make_demo.py DATASET_DIR TRACKS_DIR docs/tracker_phantom.gif
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from traineear import grading, pituitary

TRACKER = (255, 229, 0)  # BGR: cyan
REFERENCE = (255, 255, 255)
OUTLINE = (0, 230, 255)  # yellow
SHADOW = (30, 30, 30)


def median_video(results_json: Path) -> str:
    per_session = json.loads(results_json.read_text())["per_session"]
    ranked = sorted((scores["learned"]["accuracy"], name) for name, scores in per_session.items())
    return ranked[len(ranked) // 2][1]


def first_window(reference: grading.Track, seconds: int) -> tuple[int, int]:
    """Frame range of the first run of ``seconds`` annotated seconds that all have a tip."""
    tip = reference.has_tip
    for start in range(len(tip) - seconds + 1):
        frames = reference.frame[start : start + seconds]
        consecutive = np.all(np.diff(frames) == frames[1] - frames[0]) if seconds > 1 else True
        if tip[start : start + seconds].all() and consecutive:
            step = int(frames[1] - frames[0]) if seconds > 1 else 25
            return int(frames[0]), int(frames[0]) + seconds * step
    raise ValueError(f"no {seconds}-second window with a tip throughout")


def draw(image, point, trail, outlines, tips, scale):
    canvas = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    to_px = lambda p: (int(round(p[0] * scale)), int(round(p[1] * scale)))
    for polygon in outlines:
        cv2.polylines(
            canvas, [np.round(polygon * scale).astype(np.int32)], True, OUTLINE, 1, cv2.LINE_AA
        )
    for tip in tips:
        cv2.circle(canvas, to_px(tip), 9, SHADOW, 4, cv2.LINE_AA)
        cv2.circle(canvas, to_px(tip), 9, REFERENCE, 2, cv2.LINE_AA)
    for age, past in enumerate(reversed(trail), start=1):
        cv2.circle(canvas, to_px(past), max(1, 4 - age // 2), TRACKER, -1, cv2.LINE_AA)
    if point is not None:
        cv2.circle(canvas, to_px(point), 7, SHADOW, -1, cv2.LINE_AA)
        cv2.circle(canvas, to_px(point), 5, TRACKER, -1, cv2.LINE_AA)
    return canvas


def legend(width: int) -> np.ndarray:
    bar = np.full((30, width, 3), 24, np.uint8)
    font, size, colour = cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235)
    cv2.circle(bar, (14, 15), 5, TRACKER, -1, cv2.LINE_AA)
    cv2.putText(bar, "tracker (unseen surgeon)", (26, 20), font, size, colour, 1, cv2.LINE_AA)
    x = 26 + cv2.getTextSize("tracker (unseen surgeon)", font, size, 1)[0][0] + 18
    cv2.circle(bar, (x, 15), 6, REFERENCE, 2, cv2.LINE_AA)
    cv2.putText(bar, "annotated, once a second", (x + 12, 20), font, size, colour, 1, cv2.LINE_AA)
    return bar


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset")
    parser.add_argument("tracks")
    parser.add_argument("out")
    parser.add_argument("--results", default="results/pituitary-phantom/results.json")
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--width", type=int, default=360)
    parser.add_argument("--trail", type=int, default=5, help="past tracker points to show")
    args = parser.parse_args()

    name = median_video(Path(args.results))
    recording = next(r for r in pituitary.find_recordings(args.dataset) if r.name == name)
    reference = grading.load_track(Path(args.tracks) / f"{name}.annotation.csv")
    tracked = grading.load_track(Path(args.tracks) / f"{name}.learned.csv")
    start, end = first_window(reference, args.seconds)

    view, size = recording.view(), recording.frame_size()
    targets = recording.targets(view)
    annotations = {a.frame: a for a in recording.annotations}
    points = {
        int(f): (None if np.isnan(x) else (float(x), float(y)))
        for f, (x, y) in zip(tracked.frame, tracked.xy)
        if start <= f < end
    }
    scale = args.width / (view[2] - view[0])
    frames, trail = [], []
    for frame in recording.frames(view, stride=0, keep=points):
        if frame.index >= end:
            break
        point = points[frame.index]
        annotated = frame.index in annotations and targets.get(frame.index)
        outlines = (
            [p for _, p in recording.outlines_px(annotations[frame.index], view, size)]
            if annotated
            else []
        )
        canvas = draw(
            frame.image, point, trail, outlines, targets[frame.index] if annotated else [], scale
        )
        canvas = np.vstack([canvas, legend(canvas.shape[1])])
        frames.append(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)))
        trail = (trail + [point])[-args.trail :] if point is not None else []

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # One palette for the whole clip, taken from frames spread across it, so
    # colours that only appear later (and the overlay's) are represented.
    sample = frames[:: max(1, len(frames) // 8)]
    montage = Image.new("RGB", (sample[0].width * len(sample), sample[0].height))
    for i, image in enumerate(sample):
        montage.paste(image, (i * image.width, 0))
    palette = montage.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    quantized = [f.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG) for f in frames]
    quantized[0].save(
        out,
        save_all=True,
        append_images=quantized[1:],
        duration=round(1000 * tracked.step_s),
        loop=0,
        optimize=True,
    )
    reported = sum(p is not None for p in points.values())
    print(
        f"{name} ({recording.experience}, held out as {recording.fold}): frames {start} to {end}, "
        f"{len(frames)} frames, tracker reported on {reported}; wrote {out} "
        f"({out.stat().st_size / 1e6:.1f} MB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
