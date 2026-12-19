import pytest

from traineear import synthetic
from traineear.session import (
    Label,
    discover_sessions,
    load_labels,
    load_session,
    save_labels,
    write_session,
)


def test_labels_round_trip(tmp_path):
    labels = [
        Label(0, True, 10.5, 20.25),
        Label(5, True, 30.0, 40.0, occluded=True),
        Label(10, False),
    ]
    path = tmp_path / "labels.csv"
    save_labels(path, labels)
    assert load_labels(path) == {l.frame: l for l in labels}


def test_visible_label_requires_coordinates():
    with pytest.raises(ValueError):
        Label(0, True)


def test_session_round_trip_through_disk(tmp_path):
    cfg = synthetic.SyntheticConfig(name="tiny", n_frames=12)
    write_session(
        tmp_path / "tiny",
        synthetic.frames(cfg),
        synthetic.labels(cfg).values(),
        cfg.fps,
        {"synthetic": True},
    )
    sess = load_session(tmp_path / "tiny")
    frames = list(sess.frames())
    assert len(frames) == 12
    assert frames[0].image.shape == (cfg.height, cfg.width, 3)
    assert frames[3].t == pytest.approx(3 / cfg.fps, abs=1e-3)
    assert len(sess.labels) == 12
    assert sess.meta["synthetic"] is True
    # frames() must be re-iterable.
    assert len(list(sess.frames())) == 12


def test_discover_sessions_finds_nested_directories(tmp_path):
    cfg = synthetic.SyntheticConfig(name="x", n_frames=3)
    for name in ("day1/a", "day1/b"):
        write_session(tmp_path / name, synthetic.frames(cfg), synthetic.labels(cfg).values(), cfg.fps)
    names = [s.name for s in discover_sessions(tmp_path)]
    assert names == ["day1/a", "day1/b"]
