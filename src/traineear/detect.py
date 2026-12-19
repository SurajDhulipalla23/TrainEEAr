"""Tool segmentation and tooltip localisation from a single frame.

A detector is a callable ``frame -> (x, y) | None`` in pixel coordinates.
Returning ``None`` means "no confident tip in this frame"; the temporal filter
downstream decides whether to coast or drop the track.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

Point = tuple[float, float]

# HSV range of the gold ferrule used in the original pencil demo.
_GOLD_LOWER = np.array([20, 100, 100])
_GOLD_UPPER = np.array([35, 255, 255])


class Detector(Protocol):
    def __call__(self, frame: np.ndarray) -> Point | None: ...


def dark_mask(frame: np.ndarray, v_max: int = 50, include_gold: bool = False) -> np.ndarray:
    """Binary mask of dark pixels (HSV value <= ``v_max``), the tool shaft colour."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, v_max]))
    if include_gold:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, _GOLD_LOWER, _GOLD_UPPER))
    return mask


@dataclass(frozen=True)
class TopmostDetector:
    """The original heuristic: topmost pixel of the largest dark contour.

    Correct only when the tool is the largest dark region in view and points
    up the image. Kept unchanged as the baseline.
    """

    v_max: int = 50
    include_gold: bool = False

    def __call__(self, frame: np.ndarray) -> Point | None:
        mask = dark_mask(frame, self.v_max, self.include_gold)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        c = max(contours, key=cv2.contourArea)
        x, y = c[c[:, :, 1].argmin()][0]
        return float(x), float(y)


@dataclass(frozen=True)
class ShaftDetector:
    """Tip of the dark, elongated region that enters from the frame border.

    An endoscopic tool always enters the view through the image border and is
    long, thin and straight. This detector:

    1. keeps only dark contours that touch the border and are elongated, so it
       makes no assumption about which way the tool points and ignores dark
       cavities that are not shaft-shaped;
    2. fits the shaft axis and follows it past breaks (a specular highlight or
       tissue crossing the shaft) of up to ``max_gap`` px, accepting only dark
       pixels in a corridor as wide as the shaft whose flanks are not dark;
    3. returns the last dark pixel along that axis, read from the unfiltered
       mask so morphological clean-up does not shorten the tip.
    """

    v_max: int = 50
    morph_kernel: int = 5
    min_area: float = 150.0
    min_elongation: float = 2.5
    border_margin: int = 3
    max_gap: int = 80
    min_run: int = 8

    def _follow_axis(
        self, raw: np.ndarray, pts: np.ndarray, entry: np.ndarray, half_width: float
    ) -> Point | None:
        """Last shaft pixel along the fitted axis, bridging short breaks."""
        vx, vy, x0, y0 = cv2.fitLine(pts.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        origin = np.array([x0, y0], dtype=float)
        d = np.array([vx, vy], dtype=float)
        if d @ (origin - entry) < 0:
            d = -d  # point away from the border, towards the tip
        n = np.array([-d[1], d[0]])
        base_end = float(((pts - origin) @ d).max())  # far end of the cleaned contour

        ys, xs = np.nonzero(raw)
        rel = np.stack([xs, ys], axis=1) - origin
        along = rel @ d
        side = rel @ n
        ahead = along > base_end - 1.0
        if not ahead.any():
            return None
        along, side = along[ahead], side[ahead]
        perp = np.abs(side)
        bins = np.floor(along - base_end + 1.0).astype(int)
        core = perp <= half_width + 1.5
        flank = (perp > 2 * half_width) & (perp <= 4 * half_width)
        n_bins = int(bins.max()) + 1
        core_counts = np.bincount(bins[core], minlength=n_bins)
        flank_counts = np.bincount(bins[flank], minlength=n_bins)
        # A bin is shaft if it has dark pixels on the axis and its flanks are
        # mostly clear (a cavity or shadow is dark well beyond the shaft width).
        is_shaft = (core_counts >= 1) & (flank_counts <= half_width)

        end = 0
        i = 0
        while i < n_bins:
            if not is_shaft[i]:
                i += 1
                continue
            start = i
            while i < n_bins and is_shaft[i]:
                i += 1
            if start - end > self.max_gap:
                break
            # Past a break, require a run long enough to be shaft, not speckle
            # or the rim of a cavity.
            if start <= end + 1 or i - start >= self.min_run:
                end = i - 1

        at_end = core & (bins == end)
        if not at_end.any():
            return None
        # Furthest reach along the axis, centred across the shaft using the
        # last half-width of it. This is the tip of a tapered tool and the
        # middle of the end face where the shaft is cut off flat, and it does
        # not depend on which corner pixel happens to project furthest.
        last = core & (bins > end - max(int(half_width), 2)) & (bins <= end)
        tip = origin + along[at_end].max() * d + np.median(side[last]) * n
        return float(tip[0]), float(tip[1])

    def __call__(self, frame: np.ndarray) -> Point | None:
        raw = dark_mask(frame, self.v_max)
        mask = raw
        if self.morph_kernel > 1:
            k = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (self.morph_kernel, self.morph_kernel)
            )
            # Close first to bridge the specular stripe along the shaft, then
            # open to remove sensor speckle.
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)

        h, w = mask.shape
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        best: tuple[float, np.ndarray, np.ndarray, float] | None = None
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.min_area:
                continue
            pts = c[:, 0, :]
            m = self.border_margin
            on_border = (
                (pts[:, 0] <= m) | (pts[:, 0] >= w - 1 - m)
                | (pts[:, 1] <= m) | (pts[:, 1] >= h - 1 - m)
            )
            if not on_border.any():
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
            short, long = sorted((rw, rh))
            if short <= 0 or long / short < self.min_elongation:
                continue
            if best is None or area > best[0]:
                best = (area, pts, on_border, short / 2)

        if best is None:
            return None
        _, pts, on_border, half_width = best
        entry = pts[on_border].mean(axis=0)
        tip = self._follow_axis(raw, pts, entry, max(half_width, 2.0))
        if tip is not None:
            return tip
        far = pts[np.argmax(((pts - entry) ** 2).sum(axis=1))]
        return float(far[0]), float(far[1])
