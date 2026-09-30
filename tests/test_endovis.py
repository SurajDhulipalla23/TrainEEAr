import cv2
import numpy as np
import pytest

from traineear import endovis
from traineear.cli import main
from traineear.evaluate import evaluate
from traineear.metrics import Record
from traineear.session import Label, save_labels

TISSUE = (70, 80, 170)
DARK = (25, 25, 25)


def make_surgery(root, name="OP1", n=30, labelled=(0, 10, 25)):
    """A miniature surgery in the EndoVis'15 layout: a dark tool from the bottom."""
    raw, masks = root / name / "Raw", root / name / "Masks"
    raw.mkdir(parents=True)
    masks.mkdir()
    rows = []
    for i in range(n):
        tip_y = 300 - 2 * i
        img = np.full((480, 640, 3), TISSUE, np.uint8)
        cv2.line(img, (320, 479), (320, tip_y), DARK, 14)
        # The original names are zero-padded to two digits only.
        cv2.imwrite(str(raw / f"img_{i:02d}_raw.png"), img)
        if i in labelled:
            classes = np.zeros((480, 640), np.uint8)
            cv2.line(classes, (320, 479), (320, tip_y), 160, 14)
            cv2.imwrite(str(masks / f"img_{i:02d}_class.png"), classes)
            row = [f"img_{i:02d}_raw.png", "320", str(tip_y - 7), "0.0", "-1.0"]
            if i == 10:  # a second instrument in this frame
                row += ["100", "100", "1.0", "0.0"]
            rows.append(",".join(row))
    rows.append("img_05_raw.png")  # annotated frame with no visible shaft
    (root / name / f"Instruments_{name}.csv").write_text("\n".join(rows) + "\n")
    return root / name


def test_loads_frames_in_numeric_order_and_labels_by_position(tmp_path):
    sess = endovis.load_surgery(make_surgery(tmp_path, n=120, labelled=(0, 9, 10, 100)))
    assert sess.name == "endovis15-OP1"
    frames = list(sess.frames())
    assert len(frames) == 120
    assert [f.index for f in frames[:3]] == [0, 1, 2]
    assert frames[100].t == pytest.approx(100 / endovis.FPS)
    # img_100 sorts after img_99 (numeric), not after img_10 (alphabetic).
    assert sorted(sess.labels) == [0, 9, 10, 100]
    assert sess.labels[100].y == pytest.approx(300 - 200 - 7)


def test_second_instrument_becomes_an_alternative_target(tmp_path):
    sess = endovis.load_surgery(make_surgery(tmp_path))
    assert sess.labels[0].others == ()
    assert sess.labels[10].targets == ((320.0, 273.0), (100.0, 100.0))


def test_rows_without_an_instrument_are_not_scored(tmp_path):
    sess = endovis.load_surgery(make_surgery(tmp_path))
    assert 5 not in sess.labels
    assert sorted(sess.labels) == [0, 10, 25]


def test_error_is_measured_to_the_nearest_target():
    label = Label(0, True, 320.0, 273.0, others=((100.0, 100.0),))
    assert Record("s", 0, label, (103.0, 104.0), 1.0).error == pytest.approx(5.0)
    assert Record("s", 0, label, (320.0, 283.0), 1.0).error == pytest.approx(10.0)


def test_multi_target_labels_cannot_be_written_to_csv(tmp_path):
    with pytest.raises(ValueError):
        save_labels(tmp_path / "labels.csv", [Label(0, True, 1.0, 1.0, others=((2.0, 2.0),))])
    with pytest.raises(ValueError):
        Label(0, False, others=((2.0, 2.0),))


def test_evaluation_on_a_dark_tool_in_endovis_layout(tmp_path):
    make_surgery(tmp_path, "OP1")
    make_surgery(tmp_path, "OP2")
    sessions = endovis.load_endovis15_rigid(tmp_path)
    assert [s.name for s in sessions] == ["endovis15-OP1", "endovis15-OP2"]
    result = evaluate(sessions, ["shaft"])
    assert result.session_names("recorded") == ["endovis15-OP1", "endovis15-OP2"]
    overall = result.overall("recorded")["shaft"]
    assert overall["n_labelled"] == 6
    assert overall["accuracy"] == 1.0


def test_threshold_diagnostics(tmp_path):
    stats = endovis.threshold_diagnostics(make_surgery(tmp_path))
    assert stats["frames"] == 3
    assert stats["shaft_dark"] > 0.95
    assert stats["dark_on_instrument"] > 0.95


def test_missing_data_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        endovis.load_endovis15_rigid(tmp_path)


def test_cli_eval_endovis(tmp_path, capsys):
    make_surgery(tmp_path / "Training")
    out = tmp_path / "results"
    assert main(["eval", "--endovis15", str(tmp_path / "Training"), "--methods", "shaft", "--out", str(out)]) == 0
    assert "Recorded sessions" in capsys.readouterr().out
    assert (out / "error_curve_recorded.png").exists()
    assert endovis.main([str(tmp_path / "Training")]) == 0
    assert "| OP1 | 100% | 100% |" in capsys.readouterr().out


def make_test_set(root, surgeries=(("OP1", 6, (6, 8)), ("OP5", 0, (0, 3)))):
    """A miniature EndoVis'15 test set: ``Testing/<OP>/`` frames and ``GT/<OP>.csv``.

    Each surgery is (name, first frame number, labelled frame numbers). As in
    the real data, the frames of a training surgery continue its numbering and
    its ground-truth file repeats the training rows.
    """
    frames_root, gt_root = root / "Testing", root / "GT"
    gt_root.mkdir(parents=True)
    for name, first, labelled in surgeries:
        directory = frames_root / name
        directory.mkdir(parents=True)
        rows = ["img_00_raw.png,320,293,0.0,-1.0"] if first else []  # a training-set row
        for number in range(first, first + 5):
            tip_y = 300 - 2 * number
            img = np.full((480, 640, 3), TISSUE, np.uint8)
            cv2.line(img, (320, 479), (320, tip_y), DARK, 14)
            cv2.imwrite(str(directory / f"img_{number:02d}_raw.png"), img)
            if number in labelled:
                rows.append(f"img_{number:02d}_raw.png,320,{tip_y - 7},0.0,-1.0")
        (gt_root / f"{name}.csv").write_text("\n".join(rows) + "\n")
    return frames_root, gt_root


def test_test_set_recordings_are_labelled_by_position_in_their_own_sequence(tmp_path):
    frames_root, gt_root = make_test_set(tmp_path)
    recordings = endovis.testing_recordings(frames_root, gt_root)
    assert [(r.name, r.surgery) for r in recordings] == [
        ("endovis15-OP1-test", "OP1"),
        ("endovis15-OP5-test", "OP5"),
    ]
    assert all(r.masks_dir is None for r in recordings)
    op1 = recordings[0].session()
    assert len(list(op1.frames())) == 5
    # Frames 6 and 8 are the 1st and 3rd of this recording; the training-set
    # row for frame 0 in the same file belongs to the other recording.
    assert sorted(op1.labels) == [0, 2]
    assert op1.labels[0].y == pytest.approx(300 - 12 - 7)
    assert op1.meta["surgery"] == "OP1"


def test_find_recordings_combines_both_sets(tmp_path):
    make_surgery(tmp_path / "Training", "OP1", n=6, labelled=(0, 2, 4))
    testing = make_test_set(tmp_path)
    names = [r.name for r in endovis.find_recordings(tmp_path / "Training", testing)]
    assert names == ["endovis15-OP1", "endovis15-OP1-test", "endovis15-OP5-test"]
    assert [r.name for r in endovis.find_recordings(None, testing)] == names[1:]
    with pytest.raises(ValueError):
        endovis.find_recordings()


def test_cli_eval_with_the_test_set(tmp_path, capsys):
    make_surgery(tmp_path / "Training", "OP1", n=6, labelled=(0, 2, 4))
    frames_root, gt_root = make_test_set(tmp_path)
    out = tmp_path / "results"
    code = main(
        ["eval", "--endovis15", str(tmp_path / "Training"), "--endovis15-test", str(frames_root),
         str(gt_root), "--methods", "shaft", "--out", str(out)]
    )
    assert code == 0
    text = capsys.readouterr().out
    assert "endovis15-OP1-test" in text and "endovis15-OP5-test" in text
