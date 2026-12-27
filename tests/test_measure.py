import cv2
import numpy as np
import pytest

from defectvision.measure import check_quality, measure, place_name, polygons


def blank():
    return np.zeros((300, 300), np.uint8)


def test_straight_line_length_and_width():
    m = blank()
    cv2.rectangle(m, (50, 100), (249, 103), 1, -1)  # 200 x 4 px
    s = measure(m > 0, np.full((300, 300), 100, np.uint8), 0.1)
    assert s["length_mm"] == pytest.approx(20, rel=0.04)
    assert s["width_mm"] == pytest.approx(0.4, rel=0.1)
    assert s["area_mm2"] == pytest.approx(8.0)


def test_curved_line_is_longer_than_its_box():
    m = blank()
    cv2.ellipse(m, (150, 150), (100, 100), 0, 0, 180, 1, 3)
    s = measure(m > 0, m, 0.1)
    assert s["length_mm"] == pytest.approx(np.pi * 10, rel=0.08)


def test_branches_do_not_add_to_crack_length():
    m = blank()
    cv2.line(m, (50, 150), (250, 150), 1, 3)
    cv2.line(m, (150, 150), (150, 110), 1, 3)
    assert measure(m > 0, m, 0.1)["length_mm"] == pytest.approx(20, rel=0.06)


def test_broken_scratch_is_measured_end_to_end():
    m = blank()
    cv2.line(m, (20, 50), (119, 50), 1, 3)
    cv2.line(m, (140, 50), (239, 50), 1, 3)
    s = measure(m > 0, m, 0.1)
    assert s["pieces"] == 2 and s["length_mm"] == pytest.approx(22, rel=0.06)  # 2 x 10 mm and a 2 mm gap


def test_circle_diameter():
    m = blank()
    cv2.circle(m, (150, 150), 40, 1, -1)
    s = measure(m > 0, m, 0.1)
    assert s["diameter_mm"] == pytest.approx(8.1, rel=0.03) and s["minor_mm"] == pytest.approx(8.1, rel=0.03)


@pytest.mark.parametrize("shape", [(slice(0, 1), slice(0, 1)), (slice(5, 6), slice(5, 8)), (slice(298, 300), slice(298, 300))])
def test_tiny_and_edge_masks_do_not_crash(shape):
    m = np.zeros((300, 300), bool)
    m[shape] = True
    assert measure(m, np.zeros((300, 300), np.uint8), 0.1)["length_mm"] > 0


def test_photo_checks(cfg):
    q = cfg["quality"]
    sharp = np.random.default_rng(0).integers(80, 170, (200, 200, 3), np.uint8)
    assert check_quality(sharp, q)["ok"]
    assert "blurred" in check_quality(cv2.GaussianBlur(sharp, (0, 0), 9), q)["warnings"][0]
    assert any("dark" in w for w in check_quality(sharp // 12, q)["warnings"])
    assert any("bright" in w for w in check_quality(np.full((99, 99, 3), 250, np.uint8), q)["warnings"])


def test_polygons_scale_back_to_the_photo():
    m = np.zeros((50, 50), bool)
    m[10:20, 10:30] = True
    xs, ys = np.array(polygons(m, 2.0)[0]).T
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (20, 58, 20, 38)


def test_place_names():
    assert place_name(0.5, 0.5) == "centre"
    assert place_name(0.1, 0.1) == "upper left"
    assert place_name(0.9, 0.5) == "middle right"

