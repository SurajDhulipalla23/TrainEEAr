"""A learned shaft-end detector, trained on the EndoVis'15 annotations.

The threshold detectors assume the tool is the dark region of the image, which
fails on real instruments. This module learns instrument appearance instead: a
ResNet-18 encoder with a small top-down decoder predicts, at a quarter of the
input resolution,

* a heatmap that peaks at the end of each instrument shaft, and
* a background / shaft / manipulator segmentation, used only as an auxiliary
  training signal.

Evaluation is leave-one-surgery-out: the model that scores a surgery has never
seen a frame from it. Needs the optional dependencies: ``pip install -e ".[learned]"``.
"""

from __future__ import annotations

import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn

from .endovis import Recording, training_recordings

Point = tuple[float, float]

STRIDE = 4
# Output pixel i covers input pixels 4i .. 4i+3, so its centre is at 4i + 1.5.
_OFFSET = (STRIDE - 1) / 2
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_SHAFT, _MANIPULATOR = 160, 70  # grey levels in the EndoVis class masks
IGNORE = -100  # segmentation label for pixels of frames that have no mask


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 200
    # If set, overrides ``epochs`` with however many epochs give about this
    # many gradient steps, so runs on different amounts of data are comparable.
    steps: int | None = None
    batch_size: int = 8
    input_scale: float = 0.5  # images are resized by this factor before the network
    lr: float = 1e-3  # decoder and heads
    encoder_lr: float = 1e-4  # pretrained encoder
    weight_decay: float = 1e-4
    sigma: float = 2.0  # heatmap Gaussian std, in output pixels
    seg_weight: float = 0.5
    pretrained: bool = True
    seed: int = 0
    # The detection threshold is set so that this share of the model's own
    # (unaugmented) training frames produce an output.
    train_detection_rate: float = 0.95


# --------------------------------------------------------------------- data


@dataclass(frozen=True)
class Sample:
    image: np.ndarray  # BGR uint8
    # 0 background, 1 shaft, 2 manipulator; None where a frame has point
    # annotations but no reference mask (the EndoVis'15 test sequences).
    classes: np.ndarray | None
    points: tuple[Point, ...]


def load_samples(recording: Recording) -> list[Sample]:
    """The annotated frames of one recording, with masks where the data has them."""
    samples = []
    for _, image_path, points in recording.annotations():
        mask_path = recording.mask_path(image_path)
        mask = None if mask_path is None else cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None and not points:
            continue  # no visible shaft and no reference mask: nothing to learn from
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None or (mask_path is not None and mask is None):
            raise FileNotFoundError(f"missing image or mask for {image_path}")
        classes = None
        if mask is not None:
            classes = np.zeros(mask.shape, np.uint8)
            classes[mask == _SHAFT] = 1
            classes[mask == _MANIPULATOR] = 2
        samples.append(Sample(image, classes, tuple(points)))
    return samples


def samples_by_surgery(source) -> dict[str, list[Sample]]:
    """Annotated frames grouped by surgery.

    ``source`` is a list of recordings, or the path of the extracted training
    set. Every recording of a surgery lands in the same group, so holding a
    surgery out removes all of its frames.
    """
    recordings = source if isinstance(source, list) else training_recordings(source)
    groups: dict[str, list[Sample]] = {}
    for recording in recordings:
        groups.setdefault(recording.surgery, []).extend(load_samples(recording))
    return dict(sorted(groups.items()))


def pituitary_samples(recordings, scale: float) -> dict[str, list[Sample]]:
    """Annotated frames of the pituitary phantom dataset, grouped by fold.

    The frames are already resized by ``scale`` (see
    :meth:`traineear.pituitary.Recording.training_frames`), so train on them
    with ``prescaled=True`` and ``input_scale=scale``.
    """
    largest = max(max(r.view()[2] - r.view()[0], r.view()[3] - r.view()[1]) for r in recordings)
    canvas = 32 * int(np.ceil(largest * scale / 32))
    groups: dict[str, list[Sample]] = {}
    for recording in recordings:
        groups.setdefault(recording.fold, []).extend(
            Sample(image, classes, tips)
            for image, classes, tips in recording.training_frames(scale, canvas)
        )
    return dict(sorted(groups.items()))


def _scale_point(x: float, y: float, scale: float) -> Point:
    """Map a pixel-centre coordinate into an image resized by ``scale``."""
    return (x + 0.5) * scale - 0.5, (y + 0.5) * scale - 0.5


def resize_sample(sample: Sample, scale: float) -> Sample:
    if scale == 1.0:
        return sample
    h, w = sample.image.shape[:2]
    size = (round(w * scale), round(h * scale))
    classes = sample.classes
    if classes is not None:
        classes = cv2.resize(classes, size, interpolation=cv2.INTER_NEAREST)
    return Sample(
        cv2.resize(sample.image, size, interpolation=cv2.INTER_AREA),
        classes,
        tuple(_scale_point(x, y, scale) for x, y in sample.points),
    )


def augment(sample: Sample, rng: np.random.Generator) -> Sample:
    """Random flip, rotation, scale, shift and colour change, applied consistently."""
    image, classes = sample.image, sample.classes
    points = np.array(sample.points, dtype=np.float64).reshape(-1, 2)
    h, w = image.shape[:2]

    if rng.random() < 0.5:
        image = image[:, ::-1]
        if classes is not None:
            classes = classes[:, ::-1]
        points[:, 0] = w - 1 - points[:, 0]

    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-30, 30), rng.uniform(0.8, 1.25))
    M[:, 2] += rng.uniform(-0.1, 0.1, 2) * (w, h)
    image = cv2.warpAffine(np.ascontiguousarray(image), M, (w, h), flags=cv2.INTER_LINEAR)
    if classes is not None:
        classes = cv2.warpAffine(np.ascontiguousarray(classes), M, (w, h), flags=cv2.INTER_NEAREST)
    points = points @ M[:, :2].T + M[:, 2]
    inside = (points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)
    points = points[inside]

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-8, 8)) % 180
    hsv[..., 1] *= rng.uniform(0.7, 1.3)
    hsv[..., 2] *= rng.uniform(0.7, 1.3)
    image = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    contrast = rng.uniform(0.75, 1.25)
    image = np.clip((image.astype(np.float32) - 128) * contrast + 128, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:
        image = cv2.GaussianBlur(image, (5, 5), 0)

    return Sample(image, classes, tuple(map(tuple, points)))


def to_tensor(image: np.ndarray) -> torch.Tensor:
    """BGR uint8 image to a normalised RGB float tensor, channels first."""
    rgb = image[:, :, ::-1].astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(((rgb - _MEAN) / _STD).transpose(2, 0, 1)))


def render_heatmap(points, out_shape: tuple[int, int], sigma: float) -> np.ndarray:
    """A unit-height Gaussian at each point (image coordinates), at output resolution."""
    h, w = out_shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    heat = np.zeros((h, w), np.float32)
    for x, y in points:
        cx, cy = (float(x) - _OFFSET) / STRIDE, (float(y) - _OFFSET) / STRIDE
        heat = np.maximum(heat, np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2 * sigma**2)))
    return heat.astype(np.float32)


def make_batch(samples: list[Sample], sigma: float):
    """Stack samples into (images, heatmap targets, segmentation targets)."""
    images = torch.stack([to_tensor(s.image) for s in samples])
    h, w = samples[0].image.shape[:2]
    out_shape = (h // STRIDE, w // STRIDE)
    heat = torch.from_numpy(
        np.stack([render_heatmap(s.points, out_shape, sigma) for s in samples])
    ).unsqueeze(1)
    # Sample the class mask at the centre of each output pixel. Frames without
    # a mask get the ignore label, so they train the heatmap only.
    seg = torch.from_numpy(
        np.stack(
            [
                np.full(out_shape, IGNORE, np.int64)
                if s.classes is None
                else s.classes[STRIDE // 2 :: STRIDE, STRIDE // 2 :: STRIDE].astype(np.int64)
                for s in samples
            ]
        )
    )
    return images, heat, seg


# -------------------------------------------------------------------- model


def _conv_block(channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(channels),
        nn.ReLU(inplace=True),
    )


class ShaftEndNet(nn.Module):
    """ResNet-18 encoder, top-down decoder to stride 4, heatmap and segmentation heads."""

    def __init__(self, pretrained: bool = True, width: int = 64) -> None:
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = torchvision.models.resnet18(weights=weights)
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.stages = nn.ModuleList([resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4])
        self.lateral = nn.ModuleList(nn.Conv2d(c, width, 1) for c in (64, 128, 256, 512))
        self.smooth = nn.ModuleList(_conv_block(width) for _ in range(3))
        self.head = nn.Sequential(_conv_block(width), nn.Conv2d(width, 1 + 3, 1))

    def encoder_parameters(self):
        yield from self.stem.parameters()
        yield from self.stages.parameters()

    def decoder_parameters(self):
        for module in (self.lateral, self.smooth, self.head):
            yield from module.parameters()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = []
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        y = self.lateral[3](features[3])
        for level in (2, 1, 0):
            skip = self.lateral[level](features[level])
            y = self.smooth[level](skip + F.interpolate(y, size=skip.shape[-2:], mode="nearest"))
        out = self.head(y)
        return out[:, :1], out[:, 1:]  # heatmap, segmentation logits


def loss_fn(heat, seg_logits, heat_target, seg_target, seg_weight: float):
    heat_loss = ((heat - heat_target) ** 2).sum(dim=(1, 2, 3)).mean()
    labelled = seg_target != IGNORE
    if labelled.any():
        seg_loss = F.cross_entropy(seg_logits, seg_target, ignore_index=IGNORE)
    else:  # a batch made only of frames without masks
        seg_loss = seg_logits.sum() * 0.0
    return heat_loss + seg_weight * seg_loss, heat_loss.detach(), seg_loss.detach()


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------- training


def train(
    samples: list[Sample],
    cfg: TrainConfig,
    device: torch.device,
    log=print,
    prescaled: bool = False,
) -> tuple[ShaftEndNet, list[dict]]:
    """Train one model on ``samples``. Returns the model and a per-epoch loss history.

    ``prescaled`` says the samples are already at ``cfg.input_scale``.
    """
    if not prescaled:
        samples = [resize_sample(s, cfg.input_scale) for s in samples]
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = ShaftEndNet(cfg.pretrained).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.encoder_parameters()), "lr": cfg.encoder_lr},
            {"params": list(model.decoder_parameters()), "lr": cfg.lr},
        ],
        weight_decay=cfg.weight_decay,
    )
    steps_per_epoch = max(1, len(samples) // cfg.batch_size)
    epochs = cfg.epochs if cfg.steps is None else max(1, round(cfg.steps / steps_per_epoch))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * steps_per_epoch)

    def prepare(indices, seeds):
        """Augment and stack one batch on the CPU (runs in a worker thread)."""
        batch = [augment(samples[i], np.random.default_rng(int(s))) for i, s in zip(indices, seeds)]
        return make_batch(batch, cfg.sigma)

    # Decide every batch up front so the run is deterministic, then prepare
    # batches a few steps ahead in worker threads while the device trains.
    plan = []
    for _ in range(epochs):
        order = rng.permutation(len(samples))
        for step in range(steps_per_epoch):
            picked = order[step * cfg.batch_size : (step + 1) * cfg.batch_size]
            plan.append((picked, rng.integers(0, 2**63, len(picked))))

    history = []
    model.train()
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = deque(pool.submit(prepare, *plan[i]) for i in range(min(4, len(plan))))
        submitted = len(pending)
        for epoch in range(epochs):
            totals = np.zeros(2)
            for _ in range(steps_per_epoch):
                images, heat_target, seg_target = (t.to(device) for t in pending.popleft().result())
                if submitted < len(plan):
                    pending.append(pool.submit(prepare, *plan[submitted]))
                    submitted += 1
                heat, seg_logits = model(images)
                loss, heat_loss, seg_loss = loss_fn(
                    heat, seg_logits, heat_target, seg_target, cfg.seg_weight
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                totals += (float(heat_loss), float(seg_loss))
            entry = {
                "epoch": epoch + 1,
                "heat_loss": float(totals[0] / steps_per_epoch),
                "seg_loss": float(totals[1] / steps_per_epoch),
            }
            history.append(entry)
            if (epoch + 1) % 10 == 0 or epoch == 0 or epoch + 1 == epochs:
                log(
                    f"  epoch {epoch + 1:3d}  heat {entry['heat_loss']:.3f}  seg {entry['seg_loss']:.3f}"
                )
    return model, history


@torch.no_grad()
def _heatmap(model: ShaftEndNet, image: np.ndarray, device: torch.device) -> np.ndarray:
    """Heatmap of one (already resized) BGR image, at a quarter of its resolution."""
    h, w = image.shape[:2]
    x = to_tensor(image).unsqueeze(0)
    pad_h, pad_w = (-h) % 32, (-w) % 32  # the encoder halves the resolution five times
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h))
    heat, _ = model(x.to(device))
    return heat[0, 0, : -(-h // STRIDE), : -(-w // STRIDE)].cpu().numpy()


def calibrate_threshold(
    model: ShaftEndNet,
    samples: list[Sample],
    cfg: TrainConfig,
    device: torch.device,
    prescaled: bool = False,
) -> float:
    """Peak height that ``train_detection_rate`` of the training frames reach.

    Uses unaugmented training frames only, so the operating point is fixed
    without looking at any held-out recording.
    """
    model.eval()
    peaks = [
        float(
            _heatmap(
                model, s.image if prescaled else resize_sample(s, cfg.input_scale).image, device
            ).max()
        )
        for s in samples
        if s.points
    ]
    return float(np.quantile(peaks, 1.0 - cfg.train_detection_rate))


def save_checkpoint(path: Path | str, model: ShaftEndNet, cfg: TrainConfig, info: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "config": asdict(cfg), "info": info}, path)


def train_leave_one_surgery_out(
    source,
    out_dir: Path | str,
    cfg: TrainConfig | None = None,
    device: str | None = None,
    log=print,
    prescaled: bool = False,
) -> dict:
    """Train one model per group, each on every other group.

    ``source`` is a list of EndoVis recordings, the path of the extracted
    EndoVis training set, or samples already grouped (``{group: [Sample]}``,
    e.g. from :func:`pituitary_samples`). A group is whatever must be held out
    together: a surgery, or a fold of surgeons. Writes ``<out_dir>/<group>.pt``
    (the model that has NOT seen that group) and ``<out_dir>/training.json``.
    ``prescaled`` says the samples are already at ``cfg.input_scale``.
    """
    cfg = cfg or TrainConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = pick_device(device)
    data = source if isinstance(source, dict) else samples_by_surgery(source)
    if len(data) < 2:
        raise ValueError("leave-one-surgery-out needs at least two surgeries")

    summary = {"config": asdict(cfg), "device": str(dev), "folds": {}}
    for held_out in data:
        train_names = [n for n in data if n != held_out]
        samples = [s for n in train_names for s in data[n]]
        log(f"fold: hold out {held_out}, train on {', '.join(train_names)} ({len(samples)} frames)")
        start = time.time()
        model, history = train(samples, cfg, dev, log, prescaled)
        threshold = calibrate_threshold(model, samples, cfg, dev, prescaled)
        log(f"  threshold {threshold:.3f} (fires on {cfg.train_detection_rate:.0%} of training frames)")
        save_checkpoint(
            out_dir / f"{held_out}.pt",
            model,
            cfg,
            {"held_out": held_out, "trained_on": train_names, "threshold": threshold},
        )
        summary["folds"][held_out] = {
            "trained_on": train_names,
            "train_frames": len(samples),
            "seconds": round(time.time() - start, 1),
            "threshold": threshold,
            "final_heat_loss": history[-1]["heat_loss"],
            "final_seg_loss": history[-1]["seg_loss"],
            "history": history,
        }
    (out_dir / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def held_out_checkpoint(directory: Path | str, surgery: str) -> Path:
    """The checkpoint in ``directory`` that was trained without ``surgery``.

    Raises if the checkpoint's own record says it saw that surgery, so a
    mislabelled file cannot leak training data into an evaluation.
    """
    path = Path(directory) / f"{surgery}.pt"
    if not path.exists():
        raise FileNotFoundError(f"no checkpoint for held-out surgery {surgery} in {directory}")
    info = torch.load(path, map_location="cpu", weights_only=True).get("info", {})
    if info.get("held_out") != surgery or surgery in info.get("trained_on", []):
        raise ValueError(f"{path} was not trained with {surgery} held out: {info}")
    return path


# ---------------------------------------------------------------- inference


def _log_parabola_offset(before: float, centre: float, after: float) -> float:
    """Sub-pixel offset of a peak from three samples, exact for a Gaussian."""
    eps = 1e-6
    a, b, c = (np.log(max(v, eps)) for v in (before, centre, after))
    curvature = a - 2 * b + c
    if curvature >= 0:
        return 0.0
    return float(np.clip(0.5 * (a - c) / curvature, -0.5, 0.5))


def decode_peak(heat: np.ndarray, threshold: float) -> tuple[Point, float] | None:
    """Sub-pixel location (image coordinates) and height of the heatmap's peak.

    Returns ``None`` if the peak is below ``threshold``. The maximum is refined
    along each axis by fitting a parabola to the log of its two neighbours.
    """
    iy, ix = np.unravel_index(int(np.argmax(heat)), heat.shape)
    peak = float(heat[iy, ix])
    if peak < threshold:
        return None
    dx = dy = 0.0
    if 0 < ix < heat.shape[1] - 1:
        dx = _log_parabola_offset(heat[iy, ix - 1], peak, heat[iy, ix + 1])
    if 0 < iy < heat.shape[0] - 1:
        dy = _log_parabola_offset(heat[iy - 1, ix], peak, heat[iy + 1, ix])
    return (float((ix + dx) * STRIDE + _OFFSET), float((iy + dy) * STRIDE + _OFFSET)), peak


class LearnedDetector:
    """Detector interface (``frame -> (x, y) | None``) around a trained checkpoint.

    ``threshold`` defaults to the value calibrated on the checkpoint's own
    training frames (0.3 for a checkpoint that has none).
    """

    def __init__(
        self, checkpoint: Path | str, threshold: float | None = None, device: str | None = None
    ):
        self.device = pick_device(device)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.info = saved.get("info", {})
        self.scale = float(saved.get("config", {}).get("input_scale", 1.0))
        self.model = ShaftEndNet(pretrained=False)
        self.model.load_state_dict(saved["state_dict"])
        self.model.to(self.device).eval()
        self.threshold = self.info.get("threshold", 0.3) if threshold is None else threshold

    def _resized(self, frame: np.ndarray) -> np.ndarray:
        if self.scale == 1.0:
            return frame
        h, w = frame.shape[:2]
        size = (round(w * self.scale), round(h * self.scale))
        return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)

    def heatmap(self, frame: np.ndarray) -> np.ndarray:
        """Heatmap at a quarter of the (resized) network input resolution."""
        return _heatmap(self.model, self._resized(frame), self.device)

    def __call__(self, frame: np.ndarray) -> Point | None:
        found = decode_peak(self.heatmap(frame), self.threshold)
        if found is None:
            return None
        x, y = found[0]
        # Back from the resized image to the original frame's pixel coordinates.
        return (x + 0.5) / self.scale - 0.5, (y + 0.5) / self.scale - 0.5


# ------------------------------------------------------------ diagnostics


def fit_report(
    source, models_dir: Path | str, tolerance_px: float = 10.0, prescaled: bool = False
) -> dict:
    """Compare each fold's model on its training frames and on its held-out group.

    ``source`` is what :func:`train_leave_one_surgery_out` takes, and must be
    the data the models were trained on. With ``prescaled`` the samples are
    already at the models' input scale; errors are still in full-size pixels.

    For every annotated frame the heatmap peak is located without applying the
    detection threshold, so the report separates two failures: the peak being
    in the wrong place, and the peak being right but too weak to be reported.

    Per fold and split: ``reported`` (share of frames whose peak passes the
    calibrated threshold), ``median_peak``, ``located`` (share whose peak is
    within ``tolerance_px`` of an annotated shaft end) and ``median_error``.
    The held-out numbers are a diagnostic, not an operating point: choosing a
    threshold from them would be selecting on the test surgeries.
    """
    data = source if isinstance(source, dict) else samples_by_surgery(source)

    def measure(detector: LearnedDetector, samples: list[Sample]) -> dict:
        def full_size(x: float, y: float) -> Point:
            return (x + 0.5) / detector.scale - 0.5, (y + 0.5) / detector.scale - 0.5

        peaks, errors = [], []
        for s in samples:
            if not s.points:
                continue
            if prescaled:
                heat = _heatmap(detector.model, s.image, detector.device)
                points = [full_size(px, py) for px, py in s.points]
            else:
                heat, points = detector.heatmap(s.image), s.points
            found, peak = decode_peak(heat, -np.inf)
            x, y = full_size(*found)
            peaks.append(peak)
            errors.append(min(float(np.hypot(x - px, y - py)) for px, py in points))
        peaks, errors = np.array(peaks), np.array(errors)
        return {
            "frames": len(peaks),
            "reported": float((peaks >= detector.threshold).mean()),
            "median_peak": float(np.median(peaks)),
            "located": float((errors <= tolerance_px).mean()),
            "median_error": float(np.median(errors)),
        }

    report = {"tolerance_px": tolerance_px, "folds": {}}
    for held_out in data:
        detector = LearnedDetector(held_out_checkpoint(models_dir, held_out))
        training = [s for name in data if name != held_out for s in data[name]]
        report["folds"][held_out] = {
            "threshold": detector.threshold,
            "train": measure(detector, training),
            "held_out": measure(detector, data[held_out]),
        }
    return report


def fit_report_markdown(report: dict) -> str:
    tol = report["tolerance_px"]
    lines = [
        f"| Held-out surgery | Frames | Reported | Median peak | Peak within {tol:g} px | Median peak error (px) |",
        "|---|---|---|---|---|---|",
    ]
    for name, fold in report["folds"].items():
        for split, label in (("train", "its training frames"), ("held_out", f"{name} (unseen)")):
            m = fold[split]
            lines.append(
                f"| {name}: {label} | {m['frames']} | {100 * m['reported']:.0f}% | "
                f"{m['median_peak']:.2f} | {100 * m['located']:.0f}% | {m['median_error']:.1f} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Print how each fold's model does on its training frames and its held-out surgery."""
    import argparse

    parser = argparse.ArgumentParser(prog="python -m traineear.learned", description=main.__doc__)
    parser.add_argument(
        "root", help="the extracted EndoVis'15 Training directory, or the phantom dataset directory"
    )
    parser.add_argument("models", help="directory of held-out checkpoints")
    parser.add_argument(
        "--pituitary", action="store_true", help="ROOT is the pituitary phantom dataset directory"
    )
    parser.add_argument(
        "--test",
        nargs=2,
        metavar=("FRAMES", "GT"),
        help="also use the test set: its Testing directory and its ground-truth directory",
    )
    parser.add_argument("--json", metavar="PATH", help="also write the report as JSON")
    args = parser.parse_args(argv)
    if args.pituitary:
        from . import pituitary

        first = next(iter(sorted(Path(args.models).glob("*.pt"))))
        scale = float(torch.load(first, map_location="cpu", weights_only=True)["config"]["input_scale"])
        samples = pituitary_samples(pituitary.find_recordings(args.root), scale)
        report = fit_report(samples, args.models, prescaled=True)
    else:
        from .endovis import find_recordings

        report = fit_report(find_recordings(args.root, args.test), args.models)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
    print(fit_report_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
