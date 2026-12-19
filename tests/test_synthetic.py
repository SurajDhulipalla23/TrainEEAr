import numpy as np

from traineear import synthetic
from traineear.detect import dark_mask


def test_rendering_is_deterministic():
    cfg = synthetic.SyntheticConfig(name="d", n_frames=3, shadows=True, glare=True, occluder=True)
    a = [f.image for f in synthetic.frames(cfg)]
    b = [f.image for f in synthetic.frames(cfg)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_seed_changes_the_scene():
    a = next(synthetic.frames(synthetic.SyntheticConfig(name="a", n_frames=1, seed=0)))
    b = next(synthetic.frames(synthetic.SyntheticConfig(name="b", n_frames=1, seed=1)))
    assert not np.array_equal(a.image, b.image)


def test_ground_truth_tip_is_on_the_rendered_tool():
    cfg = synthetic.SyntheticConfig(name="t", n_frames=20)
    labels = synthetic.labels(cfg)
    for frame in synthetic.frames(cfg):
        lab = labels[frame.index]
        mask = dark_mask(frame.image)
        ys, xs = np.nonzero(mask)
        nearest = np.min(np.hypot(xs - lab.x, ys - lab.y))
        assert nearest < 3.0


def test_withdraw_produces_absent_frames_and_no_tool_in_view():
    cfg = synthetic.SyntheticConfig(name="w", withdraw=True, n_frames=150)
    labels = synthetic.labels(cfg)
    absent = [i for i, lab in labels.items() if not lab.visible]
    assert absent, "the tool should leave the view"
    frames = {f.index: f.image for f in synthetic.frames(cfg)}
    assert dark_mask(frames[absent[len(absent) // 2]]).sum() == 0


def test_occluder_flags_and_hides_the_tip():
    cfg = synthetic.SyntheticConfig(name="o", occluder=True, n_frames=90)
    labels = synthetic.labels(cfg)
    occluded = [i for i, lab in labels.items() if lab.occluded]
    assert occluded
    frames = {f.index: f.image for f in synthetic.frames(cfg)}
    lab = labels[60]  # the first occluder is centred on the tip at t = 2 s
    assert lab.occluded
    x, y = int(lab.x), int(lab.y)
    assert dark_mask(frames[60])[y - 5 : y + 6, x - 5 : x + 6].sum() == 0


def test_default_suite_has_unique_names_and_covers_each_condition():
    suite = synthetic.default_suite()
    assert len({c.name for c in suite}) == len(suite)
    assert any(c.entry == "left" for c in suite)
    for flag in ("shadows", "occluder", "withdraw", "glare"):
        assert any(getattr(c, flag) for c in suite)
