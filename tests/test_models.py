"""Runs the real trained models end to end. Skipped when they have not been trained yet."""
import cv2
import numpy as np
import pytest

from defectvision.config import ROOT
from defectvision.pipeline import Inspector
from defectvision.engine import keep_best
from defectvision.synth import make_sample

pytestmark = pytest.mark.skipif(
    not ((ROOT / "models/yolo_defects.onnx").exists() and (ROOT / "models/unet_defects.onnx").exists()), reason="models not trained")


@pytest.fixture(scope="module")
def inspector():
    return Inspector()


@pytest.mark.parametrize("name,seed", [("scratch", 910001), ("crack", 910002), ("dent", 910003), ("porosity", 910004), ("inclusion", 910005), ("corrosion", 910006)])
def test_finds_each_type(inspector, name, seed):
    img, found, _ = make_sample(seed, kind="painted", classes=[name])
    assert found and name in [d["type"] for d in inspector.inspect(img)["defects"]]


def test_large_photo_and_scale(inspector):
    a = make_sample(910010, kind="rolled", classes=["corrosion"])[0]
    clean = make_sample(910011, kind="rolled", clean=True)[0]
    wide = np.hstack([clean, a])
    r = inspector.inspect(wide)
    hit = next(d for d in r["defects"] if d["type"] == "corrosion")
    assert r["width"] == 1024 and hit["box"][0] >= 500
    big = inspector.inspect(cv2.resize(a, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), mm_per_pixel=0.05)
    small = inspector.inspect(a, mm_per_pixel=0.1)
    sizes = [next(d["sizes"]["area_mm2"] for d in q["defects"] if d["type"] == "corrosion") for q in (big, small)]
    assert sizes[0] == pytest.approx(sizes[1], rel=0.25)


@pytest.mark.parametrize("shape", [(60, 90), (40, 900), (512, 512)])
def test_odd_sizes(inspector, shape):
    assert inspector.inspect(np.full((*shape, 3), 128, np.uint8))["width"] == shape[1]


def test_a_photo_too_coarse_for_the_models_goes_to_review(inspector):
    r = inspector.inspect(make_sample(910011, kind="rolled", clean=True)[0], mm_per_pixel=0.5)
    assert r["verdict"] != "pass" and any("closer" in w for w in r["quality"]["warnings"])


def test_a_partly_outlined_crack_still_fails(inspector):
    """Any crack is severe, so doubt about its length must not soften the verdict."""
    r = inspector.inspect(cv2.imread(str(ROOT / "samples" / "01-cracked-casting.jpg")))
    assert r["verdict"] == "fail"


def test_overlapping_boxes_of_one_type_become_one():
    def row(x, y, kind, score):
        return [x, y, 40, 40, *[score if k == kind else 0 for k in range(6)]]
    kept = keep_best(np.array([row(50, 50, 0, .6), row(52, 50, 0, .9), row(52, 50, 1, .8), row(150, 50, 0, .5), row(9, 9, 0, .1)], np.float32), 0.2, 0.5)
    assert [(k, round(p, 1)) for k, p, _ in kept] == [(0, .9), (1, .8), (0, .5)] and kept[0][2] == [32, 30, 72, 70]
    assert keep_best(np.zeros((0, 10), np.float32), 0.2, 0.5) == []


def test_exported_models_match_the_trained_ones():
    torch = pytest.importorskip("torch", reason="only needed for training")
    from defectvision.unet import load_unet, to_tensor
    img = make_sample(910001, kind="painted", classes=["scratch"])[0]
    with torch.no_grad():
        want = load_unet(ROOT / "models/unet_defects.pt")(to_tensor(img)).softmax(1)[0].numpy()
    assert np.abs(Inspector().segmenter(img) - want).max() < 1e-3


def test_sizes_are_the_same_as_scikit_image_gives():
    skimage = pytest.importorskip("skimage.morphology", reason="only a cross-check")
    from defectvision.measure import skeletonize
    rng = np.random.default_rng(0)
    for _ in range(20):
        m = np.pad(cv2.GaussianBlur(rng.standard_normal((120, 120)).astype(np.float32), (0, 0), 4) > 0.02, 1)
        assert (skeletonize(m) == skimage.skeletonize(m)).all()
