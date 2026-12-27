import numpy as np
import pytest

from defectvision.config import CLASSES
from defectvision.pipeline import Inspector, draw_overlay, merge_boxes, window_starts, working_scale
from defectvision.measure import measure
from defectvision.severity import grade
from conftest import defect


@pytest.mark.parametrize("length", [100, 512, 513, 700, 1024, 2048])
def test_windows_cover_everything(length):
    seen = np.zeros(max(length, 512), bool)
    for s in window_starts(length, 512, 96):
        seen[s:s + 512] = True
        assert s + 512 <= max(length, 512)
    assert seen[:length].all()


def box(kind, conf, *xyxy):
    return {"type": kind, "conf": conf, "box": list(xyxy)}


def test_same_defect_in_two_windows_becomes_one():
    out = merge_boxes([box("scratch", .9, 0, 0, 100, 10), box("scratch", .6, 40, 0, 160, 10)])
    assert len(out) == 1 and out[0]["box"] == [0, 0, 160, 10] and out[0]["conf"] == .9


def test_crack_inside_a_dent_stays_separate():
    assert len(merge_boxes([box("dent", .9, 0, 0, 100, 100), box("crack", .8, 40, 40, 60, 60)])) == 2


def test_one_defect_given_two_names_keeps_the_surer_one():
    out = merge_boxes([box("inclusion", .5, 0, 0, 30, 30), box("porosity", .8, 1, 1, 30, 30)])
    assert [b["type"] for b in out] == ["porosity"]


def combine(boxes, prob, cfg):
    return Inspector._combine(None, boxes, prob, cfg["inference"])


def prob_map(kind, region, p=0.95):
    out = np.zeros((7, 200, 200), np.float32)
    out[0] = 1
    if kind:
        out[0][region], out[CLASSES.index(kind) + 1][region] = 1 - p, p
    return out


REGION = (slice(50, 80), slice(50, 90))


def test_both_models_agree(cfg):
    f, = combine([box("dent", .9, 50, 50, 90, 80)], prob_map("dent", REGION), cfg)
    assert f["source"] == "both" and not f["review_reason"] and f["mask"].sum() == 1200


def test_models_disagree_on_type_goes_to_review(cfg):
    f, = combine([box("dent", .9, 50, 50, 90, 80)], prob_map("corrosion", REGION), cfg)
    assert "disagree" in f["review_reason"]


def test_only_yolo_goes_to_review(cfg):
    f, = combine([box("crack", .9, 50, 50, 90, 80)], prob_map(None, None), cfg)
    assert f["source"] == "yolo" and f["review_reason"] and f["mask"].any()


@pytest.mark.parametrize("flip", [False, True])
def test_a_partly_outlined_scratch_is_sized_from_its_box(cfg, flip):
    """A 25 mm scratch used to be graded on the 1 mm piece the U-Net saw, and the part passed."""
    prob = prob_map("scratch", (slice(48, 53), slice(48, 53)) if not flip else (slice(48, 53), slice(147, 152)))
    f, = combine([box("scratch", .93, 10, 10, 190, 190)], prob, cfg)
    sizes = measure(f["mask"], np.zeros((200, 200), np.uint8), 0.1)
    assert "part of it" in f["review_reason"] and sizes["length_mm"] > 24
    assert grade("scratch", sizes, cfg["severity"])["severity"] == "severe"
    assert f["mask"][20, 180 if flip else 20]  # the line runs the way the outlined piece suggests


def test_only_unet_goes_to_review(cfg):
    f, = combine([], prob_map("scratch", REGION, 0.99), cfg)
    assert f["type"] == "scratch" and f["source"] == "unet" and f["review_reason"]


def test_weak_unet_spots_are_ignored(cfg):
    assert combine([], prob_map("scratch", REGION, 0.6), cfg) == []
    assert combine([], prob_map("scratch", (slice(0, 5), slice(0, 5))), cfg) == []


def test_overlay_draws_at_the_photo_edge():
    img = np.zeros((100, 100, 3), np.uint8)
    out = draw_overlay(img, [defect(box=[0, 0, 100, 100], id=12)])
    assert out.shape == img.shape and out.any() and not img.any()


@pytest.mark.parametrize("long_side,mm,scale", [
    (512, 0.10, 1), (1024, 0.05, 0.5), (500, 0.15, 1.5),  # matched to the training scale
    (500, 0.40, 2), (6144, 0.10, 0.5)])                    # held back by the limits
def test_photos_are_resized_to_the_training_scale(cfg, long_side, mm, scale):
    assert working_scale(long_side, mm, cfg["inference"]) == pytest.approx(scale)
