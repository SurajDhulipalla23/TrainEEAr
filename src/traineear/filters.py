"""Temporal filters over per-frame tip detections.

A filter exposes ``step(z, dt) -> (x, y) | None`` where ``z`` is this frame's
detection (or ``None``) and ``dt`` is the time in seconds since the previous
frame, and ``reset()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

Point = tuple[float, float]


class Filter(Protocol):
    def step(self, z: Point | None, dt: float) -> Point | None: ...
    def reset(self) -> None: ...


class NoFilter:
    """Pass detections through unchanged."""

    def step(self, z: Point | None, dt: float) -> Point | None:
        return z

    def reset(self) -> None:
        pass


class LegacyKalman:
    """The Kalman filter exactly as configured in the original scripts.

    Kept as a baseline. On clean detections at a steady frame rate it smooths
    about as well as :class:`ConstantVelocityKalman`. Its limits are
    structural: the transition assumes one time unit per frame, so behaviour
    changes with frame rate and dropped frames; the noise covariances are
    constants with no units; no detection is ever rejected, so a wrong contour
    drags the estimate; and the prediction is discarded, so there is no output
    on frames without a detection.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        kf = cv2.KalmanFilter(4, 2)
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32
        )
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-5
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-4
        kf.errorCovPost = np.eye(4, dtype=np.float32)
        kf.statePost = np.zeros((4, 1), dtype=np.float32)
        self._kf = kf

    def step(self, z: Point | None, dt: float) -> Point | None:
        self._kf.predict()
        if z is None:
            return None
        corrected = self._kf.correct(np.array(z, np.float32).reshape(2, 1))
        return float(corrected[0, 0]), float(corrected[1, 0])


@dataclass(frozen=True)
class KalmanConfig:
    """Parameters of :class:`ConstantVelocityKalman`, in physical units.

    The defaults are starting points chosen for a 640x480 view, not values
    fitted to the phantom. Fit ``sigma_meas`` and ``sigma_accel`` from labelled
    recordings before quoting results.
    """

    sigma_accel: float = 2000.0  # px/s^2, white-noise acceleration
    sigma_meas: float = 3.0  # px, detector noise
    init_speed_sigma: float = 300.0  # px/s, prior on velocity at track start
    gate: float = 13.82  # chi-square (2 dof) 99.9% bound on innovation
    max_coast_s: float = 0.4  # how long to predict without an accepted detection


class ConstantVelocityKalman:
    """Constant-velocity Kalman filter with real time steps, gating and coasting.

    State is ``[x, y, vx, vy]``. The track starts at the first detection. While
    detections are missing or rejected by the gate, the filter outputs its
    prediction for up to ``max_coast_s`` seconds, then drops the track. If a
    detection is still present when the coast budget runs out, the track
    restarts there, so a real jump is followed after one coast window. Once
    the image size is known (:meth:`set_bounds`), a coasting track is also
    dropped as soon as its prediction leaves the image: the tool has left.
    """

    _H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

    def __init__(self, config: KalmanConfig | None = None) -> None:
        self.config = config or KalmanConfig()
        self._R = np.eye(2) * self.config.sigma_meas**2
        self._bounds: tuple[float, float] | None = None
        self.reset()

    def set_bounds(self, width: float, height: float) -> None:
        self._bounds = (float(width), float(height))

    def _out_of_view(self) -> bool:
        if self._bounds is None:
            return False
        x, y = self._x[0], self._x[1]
        return not (0 <= x < self._bounds[0] and 0 <= y < self._bounds[1])

    def reset(self) -> None:
        self._x: np.ndarray | None = None
        self._P: np.ndarray | None = None
        self._coast_s = 0.0

    @property
    def tracking(self) -> bool:
        return self._x is not None

    def _start(self, z: Point) -> Point:
        c = self.config
        self._x = np.array([z[0], z[1], 0.0, 0.0])
        self._P = np.diag(
            [c.sigma_meas**2, c.sigma_meas**2, c.init_speed_sigma**2, c.init_speed_sigma**2]
        )
        self._coast_s = 0.0
        return float(z[0]), float(z[1])

    def _predict(self, dt: float) -> None:
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.config.sigma_accel**2
        Q = np.zeros((4, 4))
        for pos, vel in ((0, 2), (1, 3)):
            Q[pos, pos] = q * dt**4 / 4
            Q[pos, vel] = Q[vel, pos] = q * dt**3 / 2
            Q[vel, vel] = q * dt**2
        self._x = F @ self._x
        self._P = F @ self._P @ F.T + Q

    def step(self, z: Point | None, dt: float) -> Point | None:
        if self._x is None:
            return self._start(z) if z is not None else None

        self._predict(max(dt, 0.0))

        if z is not None:
            H = self._H
            innovation = np.asarray(z, dtype=float) - H @ self._x
            S = H @ self._P @ H.T + self._R
            if innovation @ np.linalg.solve(S, innovation) <= self.config.gate:
                K = self._P @ H.T @ np.linalg.inv(S)
                self._x = self._x + K @ innovation
                # Joseph form keeps P symmetric positive semi-definite.
                A = np.eye(4) - K @ H
                self._P = A @ self._P @ A.T + K @ self._R @ K.T
                self._coast_s = 0.0
                return float(self._x[0]), float(self._x[1])

        self._coast_s += dt
        if self._coast_s > self.config.max_coast_s or self._out_of_view():
            self.reset()
            return self._start(z) if z is not None else None
        return float(self._x[0]), float(self._x[1])
