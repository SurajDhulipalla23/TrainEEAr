"""Click-to-label tool for tooltip ground truth.

The editing logic lives in :class:`LabelEditor` so it can be tested without a
display; :func:`run_labeller` is the OpenCV window around it.
"""

from __future__ import annotations

from pathlib import Path

import cv2

from .session import Label, load_labels, save_labels

HELP = "click: tip | o: occluded | n: tool absent | x: clear | a/d: prev/next | s: save | q: save+quit"


class LabelEditor:
    """Labels for one video plus a cursor that moves in steps of ``step`` frames."""

    def __init__(self, n_frames: int, step: int = 1, labels: dict[int, Label] | None = None):
        if n_frames < 1 or step < 1:
            raise ValueError("n_frames and step must be positive")
        self.n_frames = n_frames
        self.step = step
        self.labels: dict[int, Label] = dict(labels or {})
        self.index = 0

    @property
    def current(self) -> Label | None:
        return self.labels.get(self.index)

    def set_tip(self, x: float, y: float) -> None:
        occluded = bool(self.current and self.current.occluded)
        self.labels[self.index] = Label(self.index, True, float(x), float(y), occluded)

    def mark_absent(self) -> None:
        self.labels[self.index] = Label(self.index, visible=False)

    def toggle_occluded(self) -> None:
        cur = self.current
        if cur is not None and cur.visible:
            self.labels[self.index] = Label(cur.frame, True, cur.x, cur.y, not cur.occluded)

    def clear(self) -> None:
        self.labels.pop(self.index, None)

    def next(self) -> None:
        self.index = min(self.index + self.step, self.n_frames - 1)

    def prev(self) -> None:
        self.index = max(self.index - self.step, 0)


def _draw(image, editor: LabelEditor):
    view = image.copy()
    cur = editor.current
    if cur is None:
        status = "unlabelled"
    elif not cur.visible:
        status = "tool absent"
    else:
        status = "occluded" if cur.occluded else "tip"
        colour = (0, 165, 255) if cur.occluded else (0, 255, 0)
        centre = (int(round(cur.x)), int(round(cur.y)))
        cv2.drawMarker(view, centre, colour, cv2.MARKER_CROSS, 18, 1)
        cv2.circle(view, centre, 8, colour, 1)
    hud = f"frame {editor.index + 1}/{editor.n_frames}  [{status}]  {len(editor.labels)} labelled"
    for row, text in enumerate((hud, HELP)):
        origin = (8, 20 + 20 * row)
        cv2.putText(view, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(view, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return view


def run_labeller(video: Path | str, labels_path: Path | str, step: int = 5) -> None:
    """Open ``video`` in a window and edit ``labels_path`` (created if missing)."""
    labels_path = Path(labels_path)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {video}")
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    existing = load_labels(labels_path) if labels_path.exists() else {}
    editor = LabelEditor(n_frames, step, existing)

    window = "TrainEEAr labeller"
    cv2.namedWindow(window)
    cv2.setMouseCallback(
        window,
        lambda event, x, y, *_: editor.set_tip(x, y) if event == cv2.EVENT_LBUTTONDOWN else None,
    )

    shown, image = -1, None
    try:
        while True:
            if editor.index != shown:
                cap.set(cv2.CAP_PROP_POS_FRAMES, editor.index)
                ok, image = cap.read()
                if not ok:
                    break
                shown = editor.index
            cv2.imshow(window, _draw(image, editor))
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("d"), ord(" ")):
                editor.next()
            elif key == ord("a"):
                editor.prev()
            elif key == ord("n"):
                editor.mark_absent()
            elif key == ord("o"):
                editor.toggle_occluded()
            elif key == ord("x"):
                editor.clear()
            elif key == ord("s"):
                save_labels(labels_path, editor.labels.values())
            elif key == ord("q"):
                break
    finally:
        save_labels(labels_path, editor.labels.values())
        cap.release()
        cv2.destroyAllWindows()
