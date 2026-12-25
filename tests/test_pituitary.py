import cv2
import numpy as np
import pytest

from traineear import pituitary
from traineear.cli import main

TISSUE = (150, 150, 215)  # BGR
DARK = (25, 25, 25)
W, H, CX, CY, R = 320, 240, 160, 120, 100


def tip_y(frame):
    return 150 - frame


def make_dataset(root, videos=((1, "novice"), (2, "novice"), (3, "expert")), frames=40):
    """A miniature phantom dataset: a lit circular view on black, a dark bar entering from below.

    Frames 0-9 show no instrument. From frame 10 the bar's tip rises one pixel
    per frame. Every 10th frame is annotated; frame 0 of video 1 is marked
    out of the patient.
    """
    root.mkdir(parents=True, exist_ok=True)
    rows = ["int_video,int_frame,int_second,str_instrument,ls_flt_coordinates"]
    for video, _ in videos:
        writer = cv2.VideoWriter(
            str(root / f"{video}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (W, H)
        )
        assert writer.isOpened()
        for frame in range(frames):
            img = np.zeros((H, W, 3), np.uint8)
            cv2.circle(img, (CX, CY), R, TISSUE, -1)
            if frame >= 10:
                bar = np.zeros_like(img)
                cv2.rectangle(bar, (CX - 8, tip_y(frame)), (CX + 8, H), (1, 1, 1), -1)
                inside = np.zeros_like(img)
                cv2.circle(inside, (CX, CY), R, (1, 1, 1), -1)
                img[(bar * inside).any(axis=2)] = DARK
            writer.write(img)
            if frame % 10:
                continue
            if frame < 10:
                status = "out_of_patient" if video == videos[0][0] else "no_instrument_visible"
                rows.append(f"{video},{frame},{frame // 25},{status},")
                continue
            y = tip_y(frame)
            outline = [(CX - 8, 219), (CX + 8, 219), (CX + 8, y + 10), (CX, y), (CX - 8, y + 10)]
            sep = ", " if video == videos[-1][0] else ","  # the real file uses both spacings
            coords = ",".join(f"(x={px / W}{sep}y={py / H})" for px, py in outline)
            rows.append(f'{video},{frame},{frame // 25},kerrisons,"{coords}"')
    rows.append(",,,,")  # the real file ends with an empty row
    (root / "annotations.csv").write_text("\n".join(rows) + "\n", encoding="utf-8-sig")
    lines = ["video,experience,total_mOSATS,mean_mOSATS"]
    lines += [f"{video},{level},{30 + video},3" for video, level in videos]
    (root / "mosats.csv").write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    return root


def circle_hull(size=200):
    img = np.zeros((size, size), np.uint8)
    cv2.circle(img, (size // 2, size // 2), size // 2 - 1, 255, -1)
    return pituitary.view_hull(img)


def test_read_annotations_tolerates_the_quirks_of_the_real_file(tmp_path):
    path = tmp_path / "annotations.csv"
    path.write_text(
        "int_video,int_frame,int_second,str_instrument,ls_flt_coordinates\n"
        "1,0,0,out_of_patient,\n"
        "1,25,1,no_instrument_visible,\n"
        '1,50,2,kerrisons,"(x=0.1,y=0.2),(x=0.3,y=0.2),(x=0.2,y=0.5)"\n'
        '1,50,2,blunt_dissector,"(x=0.6, y=0.2),(x=0.8, y=0.2),(x=0.7, y=0.5)"\n'
        '2,75,3, ,"(x=0.1,y=0.2),(x=0.3,y=0.2),(x=0.2,y=0.5)"\n'
        ",,,,\n",
        encoding="utf-8-sig",
    )
    ann = pituitary.read_annotations(path)
    assert [(a.frame, a.status, len(a.outlines)) for a in ann[1]] == [
        (0, pituitary.OUT_OF_PATIENT, 0),
        (25, pituitary.NO_INSTRUMENT, 0),
        (50, pituitary.INSTRUMENT, 2),
    ]
    assert [o.instrument for o in ann[1][2].outlines] == ["kerrisons", "blunt_dissector"]
    assert ann[1][2].outlines[1].polygon.tolist() == [[0.6, 0.2], [0.8, 0.2], [0.7, 0.5]]
    assert ann[2][0].outlines[0].instrument == "unknown"


def test_folds_are_balanced_for_experience():
    experts = (3, 4, 5, 6, 15)
    scores = {v: {"experience": "expert" if v in experts else "novice"} for v in range(1, 16)}
    folds = pituitary.assign_folds(scores)
    members = {}
    for video, fold in folds.items():
        members.setdefault(fold, []).append(scores[video]["experience"])
    assert len(members) == 5
    assert all(sorted(m) == ["expert", "novice", "novice"] for m in members.values())


def test_tip_is_the_far_end_of_an_outline_that_enters_at_one_place():
    hull = circle_hull()
    outline = np.array([[92, 198], [108, 198], [108, 80], [100, 60], [92, 80]], float)
    assert pituitary.derive_tip(outline, hull) == (100.0, 60.0)
    # Ragged along the edge: entry vertices alternate with ones just inside it.
    ragged = np.array(
        [[80, 196], [90, 185], [100, 198], [110, 185], [120, 196], [108, 80], [100, 60], [92, 80]],
        float,
    )
    assert pituitary.derive_tip(ragged, hull) == (100.0, 60.0)


def test_no_tip_without_a_single_entry_place():
    hull = circle_hull()
    floating = np.array([[90, 90], [110, 90], [110, 110], [90, 110]], float)
    assert pituitary.derive_tip(floating, hull) is None
    crossing = np.array([[92, 198], [108, 198], [108, 2], [92, 2]], float)
    assert pituitary.derive_tip(crossing, hull) is None
    assert pituitary.derive_tip(floating, None) is None


def test_recordings_sessions_and_labels(tmp_path):
    root = make_dataset(tmp_path / "phantom")
    recordings = pituitary.find_recordings(root)
    assert [(r.name, r.experience) for r in recordings] == [
        ("pituitary-01", "novice"),
        ("pituitary-02", "novice"),
        ("pituitary-03", "expert"),
    ]
    # Each level is dealt out on its own, so the expert shares a fold with the first novice.
    assert [r.fold for r in recordings] == ["fold1", "fold2", "fold1"]
    rec = recordings[2]  # the video written with ", " between coordinates
    x0, y0, x1, y1 = rec.view()
    assert abs(x0 - (CX - R)) <= 3 and abs(y0 - (CY - R)) <= 3
    assert abs(x1 - (CX + R)) <= 4 and abs(y1 - (CY + R)) <= 4

    session = rec.session(stride=5)
    assert sorted(session.labels) == [0, 10, 20, 30]
    assert not session.labels[0].visible
    for frame in (10, 20, 30):
        label = session.labels[frame]
        assert label.visible
        assert label.x == pytest.approx(CX - x0) and label.y == pytest.approx(tip_y(frame) - y0)
    assert session.meta["held_out_group"] == rec.fold
    assert session.meta["unscored_instrument_frames"] == 0

    frames = list(session.frames())
    assert [f.index for f in frames] == [0, 5, 10, 15, 20, 25, 30, 35]
    assert frames[2].t == pytest.approx(10 / 25.0)
    assert frames[0].image.shape[:2] == (y1 - y0, x1 - x0)


def test_training_frames_share_one_canvas(tmp_path):
    rec = pituitary.find_recordings(make_dataset(tmp_path / "phantom"))[1]
    x0, y0, _, _ = rec.view()
    frames = list(rec.training_frames(0.5, 128))
    assert len(frames) == 4
    image, classes, tips = frames[2]  # frame 20
    assert image.shape == (128, 128, 3) and classes.shape == (128, 128)
    (x, y), = tips
    assert x == pytest.approx((CX - x0 + 0.5) * 0.5 - 0.5)
    assert y == pytest.approx((tip_y(20) - y0 + 0.5) * 0.5 - 0.5)
    assert classes[int(y) + 8, int(round(x))] == 1 and classes[int(y) - 6, int(round(x))] == 0
    assert frames[0][2] == () and frames[0][1].max() == 0
    with pytest.raises(ValueError):
        list(rec.training_frames(0.5, 64))


def test_cli_eval_on_the_phantom_dataset(tmp_path, capsys):
    root = make_dataset(tmp_path / "phantom")
    code = main(
        ["eval", "--pituitary", str(root), "--methods", "shaft", "--out", str(tmp_path / "out")]
    )
    assert code == 0
    text = capsys.readouterr().out
    assert "pituitary-01" in text and "pituitary-03" in text
    assert "1 / 0 / 3" not in text and "3 / 0 / 1" in text  # present / occluded / absent
