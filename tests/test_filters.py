import numpy as np
import pytest

from traineear.filters import ConstantVelocityKalman, KalmanConfig, LegacyKalman, NoFilter

DT = 1 / 30


def _line(i: int) -> tuple[float, float]:
    """A tip moving at a constant 150 px/s in x and 60 px/s in y."""
    return 100.0 + 150.0 * i * DT, 200.0 + 60.0 * i * DT


def test_no_filter_passes_through():
    f = NoFilter()
    assert f.step((1.0, 2.0), DT) == (1.0, 2.0)
    assert f.step(None, DT) is None


def test_kalman_starts_at_first_detection():
    kf = ConstantVelocityKalman()
    assert kf.step(None, DT) is None
    assert kf.step((320.0, 240.0), DT) == (320.0, 240.0)


def test_kalman_reduces_measurement_noise():
    rng = np.random.default_rng(0)
    kf = ConstantVelocityKalman(KalmanConfig(sigma_accel=200.0, sigma_meas=3.0))
    raw_err, filt_err = [], []
    for i in range(300):
        truth = np.array(_line(i))
        z = truth + rng.normal(0, 3.0, 2)
        est = kf.step(tuple(z), DT)
        if i >= 30:
            raw_err.append(np.linalg.norm(z - truth))
            filt_err.append(np.linalg.norm(np.array(est) - truth))
    assert np.mean(filt_err) < 0.6 * np.mean(raw_err)


def test_kalman_coasts_through_a_gap_then_drops_the_track():
    kf = ConstantVelocityKalman(KalmanConfig(max_coast_s=0.2))
    for i in range(60):
        kf.step(_line(i), DT)
    # 0.2 s at 30 fps is 6 frames of coasting.
    for i in range(60, 66):
        est = kf.step(None, DT)
        assert est is not None
        assert np.linalg.norm(np.array(est) - np.array(_line(i))) < 3.0
    assert kf.step(None, DT) is None
    assert not kf.tracking


def test_kalman_rejects_an_outlier():
    kf = ConstantVelocityKalman()
    for i in range(60):
        kf.step(_line(i), DT)
    est = kf.step((600.0, 20.0), DT)  # a different contour, far away
    assert np.linalg.norm(np.array(est) - np.array(_line(60))) < 3.0


def test_kalman_follows_a_persistent_jump_after_the_coast_window():
    kf = ConstantVelocityKalman(KalmanConfig(max_coast_s=0.2))
    for i in range(60):
        kf.step(_line(i), DT)
    outputs = [kf.step((600.0, 20.0), DT) for _ in range(10)]
    assert outputs[-1] == pytest.approx((600.0, 20.0), abs=1.0)


def test_kalman_drops_a_coasting_track_that_leaves_the_image():
    kf = ConstantVelocityKalman(KalmanConfig(max_coast_s=5.0))
    kf.set_bounds(640, 480)
    # Moving down at 900 px/s from y=400: out of a 480 px image in ~3 frames.
    for i in range(30):
        kf.step((320.0, 400.0 - 900.0 * (29 - i) * DT), DT)
    outputs = [kf.step(None, DT) for _ in range(6)]
    assert outputs[0] is not None
    assert outputs[-1] is None


def test_kalman_is_frame_rate_independent():
    """Half the frames with twice the dt gives nearly the same estimate."""
    full, half = ConstantVelocityKalman(), ConstantVelocityKalman()
    for i in range(121):
        a = full.step(_line(i), DT)
        if i % 2 == 0:
            b = half.step(_line(i), 2 * DT)
    assert np.linalg.norm(np.array(a) - np.array(b)) < 1.0


def test_legacy_kalman_has_no_output_without_a_detection():
    kf = LegacyKalman()
    assert kf.step((320.0, 240.0), DT) is not None
    assert kf.step(None, DT) is None


def test_legacy_kalman_tracks_clean_detections():
    kf = LegacyKalman()
    for i in range(60):
        est = kf.step(_line(i), DT)
    assert np.linalg.norm(np.array(est) - np.array(_line(59))) < 2.0
