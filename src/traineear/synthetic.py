"""Synthetic endoscope-like sequences with exact tooltip ground truth.

These exist so the evaluation harness can be run, tested and regression-checked
before real recordings are labelled. Each scenario isolates one condition that
breaks threshold-based tracking (tool direction, dark cavities, occlusion, the
tool leaving the view, specular glare).

They are NOT a stand-in for the phantom: the scene is a flat rendering with a
hand-chosen appearance model, so absolute numbers on these sequences say how a
method responds to each condition, not how it performs on the device.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterator

import cv2
import numpy as np

from .session import Frame, Label, Session

_TISSUE_BGR = np.array([70.0, 80.0, 170.0])
_SHADOW_BGR = (22, 18, 26)
_SHAFT_BGR = (28, 28, 30)
_SHAFT_HALF_WIDTH = 7.0
_TAPER = 20.0
_PIVOT_DISTANCE = 250.0  # how far outside the frame the tool pivots (the nostril)
_WITHDRAW_WINDOWS = ((2.5, 4.5), (7.0, 8.6))  # seconds
_WITHDRAW_RAMP = 0.8  # seconds to slide out or back in
_OCCLUDER_TIMES = (2.0, 6.0)  # occluders sit where the tip is at these times
_OCCLUDER_AXES = (70, 50)


@dataclass(frozen=True)
class SyntheticConfig:
    name: str
    description: str = ""
    entry: str = "bottom"  # edge the tool enters from: "bottom" or "left"
    shadows: bool = False  # dark cavities, one larger than the tool
    occluder: bool = False  # tissue passing in front of the tool
    withdraw: bool = False  # tool slides out of view and back, twice
    glare: bool = False  # specular stripe and a moving highlight
    width: int = 640
    height: int = 480
    fps: float = 30.0
    n_frames: int = 300
    noise_sigma: float = 4.0
    seed: int = 0


def _pivot(cfg: SyntheticConfig) -> np.ndarray:
    if cfg.entry == "bottom":
        return np.array([cfg.width * 0.5, cfg.height + _PIVOT_DISTANCE])
    if cfg.entry == "left":
        return np.array([-_PIVOT_DISTANCE, cfg.height * 0.55])
    raise ValueError(f"entry must be 'bottom' or 'left', got {cfg.entry!r}")


def _working_tip(cfg: SyntheticConfig, t: float) -> np.ndarray:
    """Tip position while the tool is fully inserted: a smooth sweep plus tremor."""
    two_pi = 2 * np.pi
    x = cfg.width * 0.5 + cfg.width * 0.30 * np.sin(two_pi * 0.23 * t + 0.4)
    y = cfg.height * 0.45 + cfg.height * 0.25 * np.sin(two_pi * 0.31 * t + 1.3)
    tremor = 1.5 * np.array([np.sin(two_pi * 8.0 * t), np.cos(two_pi * 9.0 * t)])
    return np.array([x, y]) + tremor


def _insertion(cfg: SyntheticConfig, t: float) -> float:
    """Fraction of the pivot-to-tip distance the tool is inserted, 0.2 to 1."""
    if not cfg.withdraw:
        return 1.0
    out = 0.0
    for start, end in _WITHDRAW_WINDOWS:
        ramp_out = np.clip((t - start) / _WITHDRAW_RAMP, 0.0, 1.0)
        ramp_in = np.clip((end - t) / _WITHDRAW_RAMP, 0.0, 1.0)
        level = min(ramp_out, ramp_in)
        out = max(out, level * level * (3 - 2 * level))  # smoothstep
    return 1.0 - 0.8 * out


def _tip(cfg: SyntheticConfig, t: float) -> np.ndarray:
    pivot = _pivot(cfg)
    return pivot + _insertion(cfg, t) * (_working_tip(cfg, t) - pivot)


def _occluders(cfg: SyntheticConfig) -> list[np.ndarray]:
    return [_working_tip(cfg, t) for t in _OCCLUDER_TIMES] if cfg.occluder else []


def _inside_ellipse(p: np.ndarray, centre: np.ndarray, axes: tuple[int, int]) -> bool:
    d = (p - centre) / np.asarray(axes, dtype=float)
    return float(d @ d) <= 1.0


def labels(cfg: SyntheticConfig) -> dict[int, Label]:
    """Exact ground truth for every frame, computed without rendering."""
    out: dict[int, Label] = {}
    occluders = _occluders(cfg)
    for i in range(cfg.n_frames):
        tip = _tip(cfg, i / cfg.fps)
        visible = bool(0 <= tip[0] < cfg.width and 0 <= tip[1] < cfg.height)
        if not visible:
            out[i] = Label(i, visible=False)
            continue
        occluded = any(_inside_ellipse(tip, c, _OCCLUDER_AXES) for c in occluders)
        out[i] = Label(i, True, float(tip[0]), float(tip[1]), occluded)
    return out


def _tissue(cfg: SyntheticConfig, rng: np.random.Generator, gain: float = 1.0) -> np.ndarray:
    coarse = rng.normal(0.0, 1.0, (6, 8, 3)).astype(np.float32)
    texture = cv2.resize(coarse, (cfg.width, cfg.height), interpolation=cv2.INTER_CUBIC)
    return _TISSUE_BGR * gain + 22.0 * texture


def _background(cfg: SyntheticConfig, rng: np.random.Generator) -> np.ndarray:
    bg = _tissue(cfg, rng)
    if cfg.shadows:
        canvas = np.clip(bg, 0, 255).astype(np.uint8)
        w, h = cfg.width, cfg.height
        # One cavity larger than the tool's visible area, two smaller ones.
        for (fx, fy), axes in (((0.78, 0.25), (75, 55)), ((0.18, 0.2), (32, 22)), ((0.3, 0.8), (28, 20))):
            centre = (int(fx * w + rng.uniform(-15, 15)), int(fy * h + rng.uniform(-15, 15)))
            cv2.ellipse(canvas, centre, axes, rng.uniform(0, 180), 0, 360, _SHADOW_BGR, -1, cv2.LINE_AA)
        bg = cv2.GaussianBlur(canvas, (9, 9), 0).astype(np.float32)
    return bg


def _draw_tool(img: np.ndarray, cfg: SyntheticConfig, tip: np.ndarray, t: float) -> None:
    pivot = _pivot(cfg)
    axis = tip - pivot
    length = float(np.linalg.norm(axis))
    u = axis / length
    n = np.array([-u[1], u[0]])
    shoulder = tip - _TAPER * u
    poly = np.array(
        [
            pivot + _SHAFT_HALF_WIDTH * n,
            shoulder + _SHAFT_HALF_WIDTH * n,
            tip,
            shoulder - _SHAFT_HALF_WIDTH * n,
            pivot - _SHAFT_HALF_WIDTH * n,
        ]
    )
    # Sub-pixel polygon so the rendered tip sits exactly on the ground truth.
    shift = 4
    cv2.fillPoly(img, [np.round(poly * (1 << shift)).astype(np.int32)], _SHAFT_BGR, cv2.LINE_AA, shift)

    if cfg.glare:
        a = tuple(np.round(pivot + 2 * n).astype(int))
        b = tuple(np.round(shoulder + 2 * n).astype(int))
        cv2.line(img, a, b, (120, 120, 125), 2, cv2.LINE_AA)
        # A bright highlight that slides along the shaft and periodically
        # washes out the tip itself.
        distance = 60.0 + 60.0 * np.sin(2 * np.pi * 0.15 * t)
        centre = tuple(np.round(tip - distance * u).astype(int))
        angle = float(np.degrees(np.arctan2(u[1], u[0])))
        cv2.ellipse(img, centre, (22, 9), angle, 0, 360, (235, 235, 240), -1, cv2.LINE_AA)


def frames(cfg: SyntheticConfig) -> Iterator[Frame]:
    """Render the sequence. Deterministic for a given config."""
    scene_rng = np.random.default_rng(cfg.seed)
    background = _background(cfg, scene_rng)
    occluder_texture = np.clip(_tissue(cfg, scene_rng, gain=1.12), 0, 255).astype(np.uint8)
    occluder_mask = np.zeros((cfg.height, cfg.width), np.uint8)
    for centre in _occluders(cfg):
        cv2.ellipse(
            occluder_mask, tuple(np.round(centre).astype(int)), _OCCLUDER_AXES, 0, 0, 360, 255, -1
        )
    noise_rng = np.random.default_rng(cfg.seed + 1)

    for i in range(cfg.n_frames):
        t = i / cfg.fps
        img = np.clip(background, 0, 255).astype(np.uint8)
        _draw_tool(img, cfg, _tip(cfg, t), t)
        if cfg.occluder:
            img[occluder_mask > 0] = occluder_texture[occluder_mask > 0]
        noisy = img.astype(np.float32) + noise_rng.normal(0.0, cfg.noise_sigma, img.shape)
        yield Frame(i, t, np.clip(noisy, 0, 255).astype(np.uint8))


def session(cfg: SyntheticConfig) -> Session:
    """An in-memory :class:`Session` that renders frames on demand."""
    return Session(
        name=cfg.name,
        frames=lambda: frames(cfg),
        labels=labels(cfg),
        meta={"synthetic": True, "description": cfg.description},
    )


def default_suite(n_frames: int = 300, seed: int = 0) -> list[SyntheticConfig]:
    """One sequence per failure condition, plus one with everything at once."""
    base = SyntheticConfig(name="", n_frames=n_frames, seed=seed)
    return [
        replace(base, name="clean-bottom", description="Tool enters from the bottom; nothing else dark"),
        replace(base, name="clean-side", entry="left", description="Tool enters from the left"),
        replace(base, name="shadows", shadows=True, description="Dark cavities, one larger than the tool"),
        replace(base, name="occlusion", occluder=True, description="Tissue passes in front of the tool"),
        replace(base, name="withdraw", withdraw=True, description="Tool leaves the view and returns, twice"),
        replace(base, name="glare", glare=True, description="Specular stripe and moving highlight"),
        replace(
            base,
            name="combined",
            entry="left",
            shadows=True,
            occluder=True,
            withdraw=True,
            glare=True,
            description="Side entry with every condition at once",
        ),
    ]
