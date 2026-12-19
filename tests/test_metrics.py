import pytest

from traineear.metrics import Record, summarize
from traineear.session import Label


def rec(frame, label, pred, latency=1.0, session="s"):
    return Record(session, frame, label, pred, latency)


def test_summary_counts_and_rates():
    records = [
        rec(0, Label(0, True, 100, 100), (103, 104)),  # error 5
        rec(1, Label(1, True, 100, 100), (100, 120)),  # error 20
        rec(2, Label(2, True, 100, 100), None),  # miss
        rec(3, Label(3, True, 100, 100, occluded=True), (100, 108)),  # error 8, occluded
        rec(4, Label(4, False), None),  # correctly silent
        rec(5, Label(5, False), (50, 50)),  # false output
    ]
    s = summarize(records, tolerance_px=10)
    assert (s["n_labelled"], s["n_present"], s["n_occluded"], s["n_absent"]) == (6, 4, 1, 2)
    assert s["detection_rate"] == pytest.approx(3 / 4)
    assert s["false_output_rate"] == pytest.approx(1 / 2)
    assert s["accuracy"] == pytest.approx(2 / 4)  # the miss counts against accuracy
    assert s["err_median"] == pytest.approx(8.0)
    assert s["err_mean"] == pytest.approx(11.0)
    assert s["err_median_occluded"] == pytest.approx(8.0)


def test_jitter_ignores_constant_offset_and_tool_motion():
    # Output is always 5 px right of a moving tip: biased, but no jitter.
    records = [
        rec(i, Label(i, True, 100 + 10 * i, 100), (105 + 10 * i, 100)) for i in range(10)
    ]
    s = summarize(records)
    assert s["err_median"] == pytest.approx(5.0)
    assert s["jitter_px"] == pytest.approx(0.0)


def test_jitter_measures_alternating_noise_and_respects_session_boundaries():
    records = [
        rec(i, Label(i, True, 100, 100), (100 + (2 if i % 2 else -2), 100)) for i in range(10)
    ]
    assert summarize(records)["jitter_px"] == pytest.approx(4.0)
    # The same frames split across sessions with a gap: only in-session
    # consecutive pairs count.
    split = [
        rec(0, Label(0, True, 100, 100), (100, 100), session="a"),
        rec(1, Label(1, True, 100, 100), (130, 100), session="b"),
    ]
    assert summarize(split)["jitter_px"] is None


def test_undefined_metrics_are_none():
    s = summarize([rec(0, Label(0, True, 1, 1), None)])
    assert s["detection_rate"] == 0.0
    assert s["accuracy"] == 0.0
    assert s["false_output_rate"] is None
    assert s["err_median"] is None
    assert s["err_median_occluded"] is None
    assert s["jitter_px"] is None


def test_empty_records():
    s = summarize([])
    assert s["n_labelled"] == 0
    assert s["detection_rate"] is None
    assert s["latency_ms_mean"] is None
