import json
from pathlib import Path

import numpy as np
import pytest
from test_pituitary import make_dataset

from traineear import grading, pituitary

ROOT = Path(__file__).resolve().parents[1]


def track(points, step=0.2, view=100.0, frames=None, visible=None):
    frames = list(range(len(points))) if frames is None else frames
    return grading.make_track(
        "case", frames, [f * step for f in frames], points, view, step, visible=visible
    )


def test_k03_is_procedure_time_over_instrument_visible_time():
    points = [(0, 0)] * 4 + [None] * 6
    assert grading.k03(track(points)) == pytest.approx(2.5)
    assert grading.k03(track([(0, 0)] * 5)) == pytest.approx(1.0)


def test_k03_is_undefined_when_no_instrument_is_ever_in_view():
    assert grading.k03(track([None] * 5)) is None


def test_an_instrument_without_a_tip_counts_as_visible_but_adds_no_path():
    points = [(0, 0), None, (10, 0), (20, 0)]
    t = track(points, visible=[True, True, True, True])
    assert grading.k03(t) == pytest.approx(1.0)
    assert grading.k08(t)["path_length_view_widths"] == pytest.approx(0.1)


def test_k08_on_steady_motion_in_a_straight_line():
    motion = grading.k08(track([(10.0 * i, 0.0) for i in range(6)]))
    assert motion["path_length_view_widths"] == pytest.approx(0.5)
    assert motion["measured_s"] == pytest.approx(1.0)
    assert motion["speed_view_widths_per_s"] == pytest.approx(0.5)
    assert motion["smoothness_mean_jerk_view_widths_per_s3"] == pytest.approx(0.0, abs=1e-9)


def test_k08_is_in_view_widths_so_the_same_motion_in_a_larger_view_scores_the_same():
    small = grading.k08(track([(10.0 * i, 0.0) for i in range(6)], view=100.0))
    large = grading.k08(track([(20.0 * i, 0.0) for i in range(6)], view=200.0))
    assert small == pytest.approx(large)


def test_jerk_of_a_cubic_is_its_third_derivative():
    step = 0.5
    points = [((i * step) ** 3, 0.0) for i in range(7)]
    motion = grading.k08(track(points, step=step, view=1.0))
    assert motion["smoothness_mean_jerk_view_widths_per_s3"] == pytest.approx(6.0)


def test_a_gap_in_the_track_adds_no_path_and_breaks_runs():
    points = [(0, 0), (10, 0), None, (500, 0), (510, 0)]
    motion = grading.k08(track(points))
    assert motion["path_length_view_widths"] == pytest.approx(0.2)
    assert motion["measured_s"] == pytest.approx(0.4)
    assert motion["smoothness_mean_jerk_view_widths_per_s3"] is None


def test_frames_that_were_not_sampled_also_break_the_path():
    points = [(0, 0), (10, 0), (500, 0), (510, 0)]
    motion = grading.k08(track(points, frames=[0, 1, 10, 11]))
    assert motion["path_length_view_widths"] == pytest.approx(0.2)


def test_a_track_with_no_two_consecutive_tips_has_no_motion_values():
    motion = grading.k08(track([(0, 0), None, (5, 5), None]))
    assert motion["path_length_view_widths"] is None
    assert motion["speed_view_widths_per_s"] is None


def test_visible_intervals_are_the_spans_with_an_instrument_in_view():
    points = [None, (0, 0), (0, 0), None, None, (0, 0)]
    spans = grading.visible_intervals(track(points, step=1.0))
    assert spans == [(1.0, 3.0), (5.0, 6.0)]


def test_at_frames_keeps_only_the_named_frames():
    full = track([(float(i), 0.0) for i in range(11)], step=0.2)
    sparse = full.at_frames([0, 5, 10], step_s=1.0)
    assert sparse.frame.tolist() == [0, 5, 10]
    assert grading.k08(sparse)["path_length_view_widths"] == pytest.approx(0.1)


def test_tracks_survive_saving_and_loading(tmp_path):
    original = track([(1.5, 2.5), None, (3.0, 4.0)], visible=[True, True, True])
    grading.save_track(tmp_path / "t.csv", original)
    loaded = grading.load_track(tmp_path / "t.csv")
    assert loaded.case == "case" and loaded.view_px == 100.0 and loaded.step_s == 0.2
    assert loaded.visible.tolist() == [True, True, True]
    np.testing.assert_allclose(loaded.xy, original.xy)
    np.testing.assert_allclose(loaded.t, original.t)


# ---------------------------------------------------------------- thresholds


def test_the_shipped_thresholds_file_sets_nothing():
    thresholds = grading.load_thresholds(ROOT / "thresholds.yaml")
    assert set(thresholds) == set(grading.CRITERIA)
    assert all(v is None for entry in thresholds.values() for v in entry.values())


def test_without_a_faculty_threshold_every_result_needs_review():
    assert grading.status_of(0.99, {}, grading.K03) == grading.NEEDS_REVIEW
    assert grading.status_of(0.99, {"K-03": {"min_confidence": None}}, "K-03") == "needs review"
    assert grading.status_of(None, {"K-03": {"min_confidence": 0.5}}, "K-03") == "needs review"


def test_a_result_is_reported_only_when_it_meets_the_faculty_threshold(tmp_path):
    path = tmp_path / "thresholds.yaml"
    path.write_text("K-03:\n  min_confidence: 0.8\nK-08:\n  min_confidence: null\n")
    thresholds = grading.load_thresholds(path)
    assert grading.status_of(0.9, thresholds, "K-03") == grading.REPORTED
    assert grading.status_of(0.7, thresholds, "K-03") == grading.NEEDS_REVIEW
    assert grading.status_of(0.9, thresholds, "K-08") == grading.NEEDS_REVIEW


def test_case_result_follows_the_checklist_format_and_never_grades():
    result = grading.case_result(track([None, (0, 0), (10, 0), None], step=1.0))
    assert result["case_id"] == "case" and result["spec_version"] == "0.1"
    assert [r["id"] for r in result["results"]] == ["K-03", "K-08"]
    for entry in result["results"]:
        assert {"id", "value", "method", "confidence", "evidence", "reviewed_by_human"} <= set(entry)
        assert entry["method"] == "auto" and entry["reviewed_by_human"] is False
        assert entry["confidence"] is None and entry["status"] == "needs review"
        assert entry["evidence"] == [{"source": "ENDO", "start_s": 1.0, "end_s": 3.0}]
    k03, k08 = result["results"]
    assert k03["value"] == pytest.approx(2.0)
    assert k08["value"]["nasal"]["path_length_view_widths"] == pytest.approx(0.1)
    text = json.dumps(result).lower()
    assert "pass" not in text and "fail" not in text


# ------------------------------------------------------- the phantom dataset


def test_annotation_track_of_a_phantom_recording(tmp_path):
    recording = pituitary.find_recordings(make_dataset(tmp_path / "phantom"))[0]
    reference = grading.annotation_track(recording)
    assert reference.frame.tolist() == [0, 10, 20, 30]
    assert reference.visible.tolist() == [False, True, True, True]
    assert reference.step_s == pytest.approx(0.4)
    assert grading.k03(reference) == pytest.approx(4 / 3)
    view = recording.view()
    # The bar's tip rises one pixel per frame: 20 px over the two annotated steps.
    path = grading.k08(reference)["path_length_view_widths"]
    assert path == pytest.approx(20 / (view[2] - view[0]), rel=0.15)
