import cv2
import numpy as np
import pytest

from traineear.detect import ShaftDetector, TopmostDetector, dark_mask

W, H = 640, 480
TISSUE = (70, 80, 170)
DARK = (25, 25, 25)


def scene() -> np.ndarray:
    return np.full((H, W, 3), TISSUE, np.uint8)


def draw_tool(img, start, tip, width=14):
    cv2.line(img, start, tip, DARK, width)


def dist(a, b) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def test_dark_mask_selects_only_dark_pixels():
    img = scene()
    draw_tool(img, (320, H - 1), (320, 200))
    mask = dark_mask(img)
    assert mask[300, 320] == 255
    assert mask[100, 100] == 0


def test_both_detectors_find_a_tool_pointing_up():
    img = scene()
    draw_tool(img, (320, H - 1), (320, 200))
    # cv2.line has round caps, so the tip is half a width beyond the endpoint.
    expected = (320, 193)
    assert dist(TopmostDetector()(img), expected) < 4
    assert dist(ShaftDetector()(img), expected) < 4


def test_shaft_detector_handles_a_tool_from_the_side():
    img = scene()
    draw_tool(img, (0, 300), (400, 330))
    expected = (407, 330)
    assert dist(ShaftDetector()(img), expected) < 5
    # The original heuristic returns the top of the shaft at the border instead.
    assert dist(TopmostDetector()(img), expected) > 300


def test_shaft_detector_ignores_a_larger_dark_cavity():
    img = scene()
    draw_tool(img, (320, H - 1), (320, 250))
    cv2.ellipse(img, (500, 120), (90, 70), 0, 0, 360, DARK, -1)
    expected = (320, 243)
    assert dist(ShaftDetector()(img), expected) < 4
    assert dist(TopmostDetector()(img), expected) > 150


def test_shaft_detector_bridges_a_break_in_the_shaft():
    img = scene()
    draw_tool(img, (320, H - 1), (320, 150))
    cv2.rectangle(img, (300, 280), (340, 320), (240, 240, 240), -1)  # specular highlight
    assert dist(ShaftDetector()(img), (320, 143)) < 4


def test_shaft_detector_does_not_bridge_a_long_break():
    img = scene()
    draw_tool(img, (320, H - 1), (320, 100))
    cv2.rectangle(img, (300, 200), (340, 350), TISSUE, -1)  # 150 px hidden
    tip = ShaftDetector(max_gap=80)(img)
    assert dist(tip, (320, 350)) < 6


def test_shaft_detector_does_not_extend_into_a_cavity_beyond_the_tip():
    img = scene()
    draw_tool(img, (320, H - 1), (320, 300))
    cv2.ellipse(img, (320, 180), (80, 60), 0, 0, 360, DARK, -1)  # starts 53 px past the tip
    assert dist(ShaftDetector()(img), (320, 293)) < 4


@pytest.mark.parametrize("detector", [TopmostDetector(), ShaftDetector()])
def test_no_detection_in_an_empty_scene(detector):
    assert detector(scene()) is None


def test_shaft_detector_rejects_a_dark_blob_on_the_border():
    img = scene()
    cv2.circle(img, (0, 240), 60, DARK, -1)
    assert ShaftDetector()(img) is None
