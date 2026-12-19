import pytest

from traineear.label import LabelEditor
from traineear.session import Label


def test_click_sets_a_visible_tip():
    ed = LabelEditor(100, step=5)
    ed.set_tip(12, 34)
    assert ed.current == Label(0, True, 12.0, 34.0)


def test_navigation_steps_and_clamps():
    ed = LabelEditor(12, step=5)
    ed.prev()
    assert ed.index == 0
    ed.next()
    ed.next()
    assert ed.index == 10
    ed.next()
    assert ed.index == 11
    ed.prev()
    assert ed.index == 6


def test_occluded_toggles_and_survives_a_re_click():
    ed = LabelEditor(10)
    ed.toggle_occluded()  # nothing to toggle yet
    assert ed.current is None
    ed.set_tip(1, 2)
    ed.toggle_occluded()
    assert ed.current.occluded
    ed.set_tip(3, 4)
    assert ed.current == Label(0, True, 3.0, 4.0, occluded=True)
    ed.toggle_occluded()
    assert not ed.current.occluded


def test_absent_and_clear():
    ed = LabelEditor(10)
    ed.mark_absent()
    assert ed.current == Label(0, False)
    ed.toggle_occluded()  # no effect on an absent label
    assert ed.current == Label(0, False)
    ed.clear()
    assert ed.current is None


def test_existing_labels_are_kept():
    ed = LabelEditor(10, labels={3: Label(3, True, 1.0, 1.0)})
    assert len(ed.labels) == 1


def test_invalid_arguments():
    with pytest.raises(ValueError):
        LabelEditor(0)
    with pytest.raises(ValueError):
        LabelEditor(10, step=0)
