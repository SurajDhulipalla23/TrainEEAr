import json

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from test_endovis import make_surgery  # noqa: E402

from traineear import endovis, learned  # noqa: E402
from traineear.cli import main  # noqa: E402
from traineear.evaluate import evaluate  # noqa: E402
from traineear.track import build_tracker  # noqa: E402


@pytest.mark.parametrize("point", [(101.5, 57.5), (320.0, 240.0), (13.2, 400.9), (600.7, 33.3)])
def test_heatmap_round_trip_is_sub_pixel(point):
    heat = learned.render_heatmap([point], (120, 160), sigma=2.0)
    assert heat.dtype == np.float32
    assert heat.max() > 0.9
    (x, y), peak = learned.decode_peak(heat, threshold=0.3)
    assert np.hypot(x - point[0], y - point[1]) < 0.75


def test_heatmap_of_two_points_has_two_peaks():
    heat = learned.render_heatmap([(100, 100), (500, 300)], (120, 160), sigma=2.0)
    assert heat[24:26, 24:26].max() > 0.9
    assert heat[74:76, 124:126].max() > 0.9


def test_decode_returns_none_below_threshold():
    assert learned.decode_peak(np.full((120, 160), 0.1, np.float32), threshold=0.3) is None


def sample_with_blob(point=(400.0, 200.0)):
    image = np.full((480, 640, 3), (70, 80, 170), np.uint8)
    classes = np.zeros((480, 640), np.uint8)
    cv2.circle(classes, (int(point[0]), int(point[1])), 12, 1, -1)
    cv2.circle(image, (int(point[0]), int(point[1])), 12, (25, 25, 25), -1)
    return learned.Sample(image, classes, (point,))


def test_augmentation_moves_points_with_the_mask():
    rng = np.random.default_rng(0)
    sample = sample_with_blob()
    kept = 0
    for _ in range(40):
        out = learned.augment(sample, rng)
        assert out.image.shape == sample.image.shape and out.image.dtype == np.uint8
        for x, y in out.points:
            kept += 1
            assert out.classes[int(round(y)), int(round(x))] == 1
    assert kept > 20


def test_batch_shapes_and_types():
    images, heat, seg = learned.make_batch([sample_with_blob(), sample_with_blob((50.0, 50.0))], 2.0)
    assert images.shape == (2, 3, 480, 640) and images.dtype == torch.float32
    assert heat.shape == (2, 1, 120, 160) and heat.dtype == torch.float32
    assert seg.shape == (2, 120, 160) and seg.dtype == torch.int64
    assert seg[0, 50, 100] == 1  # the blob at (400, 200), sampled at a quarter resolution


def test_model_output_is_a_quarter_of_the_input():
    model = learned.ShaftEndNet(pretrained=False).eval()
    with torch.no_grad():
        heat, seg = model(torch.zeros(1, 3, 96, 128))
    assert heat.shape == (1, 1, 24, 32)
    assert seg.shape == (1, 3, 24, 32)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Two miniature surgeries and one barely-trained model per held-out surgery."""
    root = tmp_path_factory.mktemp("endovis") / "Training"
    for name in ("OP1", "OP2"):
        make_surgery(root, name, n=6, labelled=(0, 2, 4))
    out = root.parent / "models"
    cfg = learned.TrainConfig(epochs=1, batch_size=2, pretrained=False)
    summary = learned.train_leave_one_surgery_out(root, out, cfg, device="cpu", log=lambda *_: None)
    return root, out, summary


def test_one_checkpoint_per_held_out_surgery(trained):
    root, out, summary = trained
    assert set(summary["folds"]) == {"OP1", "OP2"}
    assert summary["folds"]["OP1"]["trained_on"] == ["OP2"]
    assert json.loads((out / "training.json").read_text())["config"]["epochs"] == 1
    assert learned.held_out_checkpoint(out, "OP1") == out / "OP1.pt"


def test_a_checkpoint_that_saw_the_surgery_is_refused(trained, tmp_path):
    _, out, _ = trained
    # A copy of the model trained on OP2, filed as if OP2 had been held out.
    (tmp_path / "OP2.pt").write_bytes((out / "OP1.pt").read_bytes())
    with pytest.raises(ValueError):
        learned.held_out_checkpoint(tmp_path, "OP2")
    with pytest.raises(FileNotFoundError):
        learned.held_out_checkpoint(tmp_path, "OP9")


def test_detector_handles_sizes_that_are_not_multiples_of_32(trained):
    _, out, _ = trained
    detector = learned.LearnedDetector(out / "OP1.pt", device="cpu")
    # Frames are halved before the network, whose output is a quarter of that.
    assert detector.scale == 0.5
    assert detector.heatmap(np.zeros((250, 330, 3), np.uint8)).shape == (32, 42)
    result = detector(np.zeros((480, 640, 3), np.uint8))
    assert result is None or len(result) == 2


def test_threshold_is_calibrated_on_training_frames_and_stored(trained):
    _, out, summary = trained
    stored = learned.LearnedDetector(out / "OP1.pt", device="cpu")
    assert stored.threshold == pytest.approx(summary["folds"]["OP1"]["threshold"])
    assert learned.LearnedDetector(out / "OP1.pt", threshold=0.9, device="cpu").threshold == 0.9


def test_resizing_a_sample_keeps_points_on_the_mask():
    half = learned.resize_sample(sample_with_blob((400.0, 200.0)), 0.5)
    assert half.image.shape == (240, 320, 3) and half.classes.shape == (240, 320)
    (x, y), = half.points
    assert (x, y) == pytest.approx((199.75, 99.75))
    assert half.classes[int(round(y)), int(round(x))] == 1


def test_detector_maps_peaks_back_to_original_pixels(trained, monkeypatch):
    _, out, _ = trained
    detector = learned.LearnedDetector(out / "OP1.pt", threshold=0.3, device="cpu")
    target = (411.0, 137.0)  # in a 640x480 frame
    half = learned._scale_point(*target, 0.5)
    monkeypatch.setattr(
        detector, "heatmap", lambda frame: learned.render_heatmap([half], (60, 80), sigma=2.0)
    )
    x, y = detector(np.zeros((480, 640, 3), np.uint8))
    assert np.hypot(x - target[0], y - target[1]) < 1.5


def test_learned_methods_need_a_checkpoint():
    with pytest.raises(ValueError):
        build_tracker("learned")


def test_learned_methods_run_in_the_evaluation(trained):
    root, out, _ = trained
    sessions = endovis.load_endovis15_rigid(root)
    result = evaluate(
        sessions,
        ["shaft", "learned", "learned+kf"],
        checkpoint_for=lambda s: learned.held_out_checkpoint(out, s.meta["surgery"]),
    )
    for method in ("learned", "learned+kf"):
        assert len(result.records[method]) == 6
    assert result.overall("recorded")["shaft"]["accuracy"] == 1.0


def test_cli_eval_with_learned_checkpoints(trained, tmp_path, capsys):
    root, out, _ = trained
    code = main(["eval", "--endovis15", str(root), "--learned", str(out), "--out", str(tmp_path / "r")])
    assert code == 0
    data = json.loads((tmp_path / "r" / "results.json").read_text())
    assert data["methods"][-2:] == ["learned", "learned+kf"]
    capsys.readouterr()
    assert main(["eval", "--synthetic", "--learned", str(out), "--out", str(tmp_path / "x")]) == 1
    assert main(["eval", "--endovis15", str(root), "--methods", "learned", "--out", str(tmp_path / "y")]) == 1


def test_fit_report_covers_training_and_held_out_frames(trained, tmp_path, capsys):
    root, out, _ = trained
    report = learned.fit_report(root, out)
    assert set(report["folds"]) == {"OP1", "OP2"}
    fold = report["folds"]["OP1"]
    assert fold["train"]["frames"] == 3 and fold["held_out"]["frames"] == 3
    # The threshold is the 5% quantile of the training peaks, which with only
    # three frames lies just above the weakest one.
    assert fold["train"]["reported"] >= 2 / 3
    assert 0.0 <= fold["held_out"]["located"] <= 1.0
    assert learned.main([str(root), str(out), "--json", str(tmp_path / "fit.json")]) == 0
    assert "OP1: its training frames" in capsys.readouterr().out
    assert json.loads((tmp_path / "fit.json").read_text())["tolerance_px"] == 10.0


def test_frames_without_masks_train_the_heatmap_only():
    with_mask = sample_with_blob()
    without = learned.Sample(with_mask.image, None, with_mask.points)
    rng = np.random.default_rng(0)
    assert learned.augment(without, rng).classes is None
    assert learned.resize_sample(without, 0.5).classes is None
    _, heat, seg = learned.make_batch([with_mask, without], 2.0)
    assert (seg[1] == learned.IGNORE).all() and (seg[0] != learned.IGNORE).all()
    assert heat[1].max() > 0.9

    logits = torch.zeros(1, 3, 120, 160, requires_grad=True)
    prediction = torch.zeros(1, 1, 120, 160, requires_grad=True)
    loss, _, seg_loss = learned.loss_fn(prediction, logits, heat[1:], seg[1:], 0.5)
    assert torch.isfinite(loss) and float(seg_loss) == 0.0
    loss.backward()  # still differentiable when no pixel has a segmentation label


def test_step_budget_sets_the_number_of_epochs():
    samples = [sample_with_blob() for _ in range(4)]
    cfg = learned.TrainConfig(steps=3, batch_size=2, pretrained=False, input_scale=0.25)
    _, history = learned.train(samples, cfg, torch.device("cpu"), log=lambda *_: None)
    assert len(history) == 2  # 2 steps per epoch, so 3 steps round to 2 epochs


def test_holding_out_a_surgery_removes_all_of_its_recordings(tmp_path):
    from test_endovis import make_test_set

    for name in ("OP1", "OP2"):
        make_surgery(tmp_path / "Training", name, n=6, labelled=(0, 2, 4))
    recordings = endovis.find_recordings(tmp_path / "Training", make_test_set(tmp_path))
    groups = learned.samples_by_surgery(recordings)
    assert {k: len(v) for k, v in groups.items()} == {"OP1": 5, "OP2": 3, "OP5": 2}
    assert sum(s.classes is None for s in groups["OP1"]) == 2  # its test-set frames
    assert all(s.classes is None for s in groups["OP5"])

    cfg = learned.TrainConfig(steps=1, batch_size=2, pretrained=False, input_scale=0.25)
    out = tmp_path / "models"
    summary = learned.train_leave_one_surgery_out(recordings, out, cfg, device="cpu", log=lambda *_: None)
    assert summary["folds"]["OP1"]["trained_on"] == ["OP2", "OP5"]
    assert summary["folds"]["OP1"]["train_frames"] == 5
    assert summary["folds"]["OP5"]["train_frames"] == 8

    sessions = [r.session() for r in recordings]
    result = evaluate(
        sessions, ["learned"], checkpoint_for=lambda s: learned.held_out_checkpoint(out, s.meta["surgery"])
    )
    assert len(result.records["learned"]) == 10
    report = learned.fit_report(recordings, out)
    assert report["folds"]["OP1"]["held_out"]["frames"] == 5


def test_training_on_the_phantom_dataset_holds_out_a_fold(tmp_path):
    from test_pituitary import make_dataset

    from traineear import pituitary

    recordings = pituitary.find_recordings(make_dataset(tmp_path / "phantom"))
    samples = learned.pituitary_samples(recordings, 0.5)
    assert {fold: len(group) for fold, group in samples.items()} == {"fold1": 8, "fold2": 4}
    assert {s.image.shape for group in samples.values() for s in group} == {(128, 128, 3)}

    cfg = learned.TrainConfig(steps=1, batch_size=2, pretrained=False, input_scale=0.5)
    out = tmp_path / "models"
    summary = learned.train_leave_one_surgery_out(
        samples, out, cfg, device="cpu", log=lambda *_: None, prescaled=True
    )
    assert summary["folds"]["fold1"]["trained_on"] == ["fold2"]
    assert summary["folds"]["fold1"]["train_frames"] == 4

    sessions = [r.session() for r in recordings]
    result = evaluate(
        sessions,
        ["learned"],
        checkpoint_for=lambda s: learned.held_out_checkpoint(out, s.meta["held_out_group"]),
    )
    assert len(result.records["learned"]) == 12
    report = learned.fit_report(samples, out, prescaled=True)
    assert report["folds"]["fold2"]["held_out"]["frames"] == 3
    assert report["folds"]["fold2"]["train"]["frames"] == 6


def test_grading_the_phantom_dataset_writes_cases_and_a_report(tmp_path, capsys):
    from test_pituitary import make_dataset

    from traineear import pituitary

    root = make_dataset(tmp_path / "phantom")
    samples = learned.pituitary_samples(pituitary.find_recordings(root), 0.5)
    cfg = learned.TrainConfig(steps=1, batch_size=2, pretrained=False, input_scale=0.5)
    learned.train_leave_one_surgery_out(
        samples, tmp_path / "models", cfg, device="cpu", log=lambda *_: None, prescaled=True
    )
    out, tracks = tmp_path / "grading", tmp_path / "tracks"
    args = ["grade", "--pituitary", str(root), "--learned", str(tmp_path / "models")]
    args += ["--out", str(out), "--tracks", str(tracks), "--thresholds", str(tmp_path / "none")]
    args += ["--bootstrap", "50"]
    assert main(args) == 0
    assert "every result needs review" in capsys.readouterr().out
    assert len(list(tracks.glob("*.csv"))) == 9  # annotation and two trackers per case
    case = json.loads((out / "cases" / "pituitary-01.json").read_text())
    assert [r["id"] for r in case["results"]] == ["K-03", "K-08"]
    assert all(r["status"] == "needs review" for r in case["results"])
    report = json.loads((out / "metrics.json").read_text())
    assert report["cases"] == 3 and report["experts"] == 1
    assert list(report["agreement"]) == ["learned, annotated frames", "learned+kf, annotated frames"]

    # A second run reads the cached tracks and does not track again.
    assert main(args) == 0
    assert "tracking" not in capsys.readouterr().out
