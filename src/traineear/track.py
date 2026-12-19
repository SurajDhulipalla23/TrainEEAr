"""Trackers: a per-frame detector followed by a temporal filter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .detect import Detector, Point, ShaftDetector, TopmostDetector
from .filters import ConstantVelocityKalman, Filter, LegacyKalman, NoFilter


@dataclass
class Tracker:
    name: str
    detector: Detector
    filter: Filter

    def step(self, frame: np.ndarray, dt: float) -> Point | None:
        """Process one frame taken ``dt`` seconds after the previous one."""
        set_bounds = getattr(self.filter, "set_bounds", None)
        if set_bounds is not None:
            set_bounds(frame.shape[1], frame.shape[0])
        return self.filter.step(self.detector(frame), dt)

    def reset(self) -> None:
        self.filter.reset()


# name -> (detector factory, filter factory). The first three reproduce or
# isolate the original scripts; the rest are the improved pipeline and its
# ablations.
_METHODS: dict[str, tuple[Callable[[], Detector], Callable[[], Filter]]] = {
    "topmost": (TopmostDetector, NoFilter),
    "topmost+legacy-kf": (TopmostDetector, LegacyKalman),
    "topmost+kf": (TopmostDetector, ConstantVelocityKalman),
    "shaft": (ShaftDetector, NoFilter),
    "shaft+kf": (ShaftDetector, ConstantVelocityKalman),
}

METHODS: tuple[str, ...] = tuple(_METHODS)
DEFAULT_METHOD = "shaft+kf"


def build_tracker(name: str, *, include_gold: bool = False) -> Tracker:
    """Build a fresh tracker by method name (see :data:`METHODS`)."""
    try:
        make_detector, make_filter = _METHODS[name]
    except KeyError:
        raise ValueError(f"unknown method {name!r}; choose from {', '.join(METHODS)}") from None
    detector = make_detector()
    if include_gold:
        if not isinstance(detector, TopmostDetector):
            raise ValueError("include_gold is only supported by the topmost detector")
        detector = TopmostDetector(include_gold=True)
    return Tracker(name, detector, make_filter())
