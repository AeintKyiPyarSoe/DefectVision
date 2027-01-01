import cv2
import numpy as np
import pytest

from defectvision.config import CLASSES
from defectvision.convert import convert
from defectvision.synth import SURFACES, UNSEEN_SURFACE, make_sample


@pytest.mark.parametrize("name", CLASSES)
def test_each_defect_is_visible_under_its_mask(name):
    img, found, _ = make_sample(5, kind="painted", classes=[name])
    assert [n for n, _ in found] == [name]
    assert img.shape == (512, 512, 3) and img.dtype == np.uint8 and found[0][1].sum() >= 25


def test_samples_repeat_and_surfaces_work():
    assert (make_sample(9)[0] == make_sample(9)[0]).all()
    for k in [*SURFACES, UNSEEN_SURFACE]:
        assert make_sample(1, kind=k, clean=True)[1] == []


def test_unet_shape_and_reload(tmp_path):
    torch = pytest.importorskip("torch", reason="only needed for training")
    from defectvision.unet import UNet, load_unet, save_unet, to_tensor
    net = UNet(base=8).eval()
    x = to_tensor(np.random.default_rng(0).integers(0, 255, (64, 96, 3), np.uint8))
    save_unet(net, tmp_path / "u.pt")
    with torch.no_grad():
        a, b = net(x), load_unet(tmp_path / "u.pt")(x)
    assert a.shape == (1, 7, 64, 96) and torch.allclose(a, b, atol=0.02)


def test_own_photos_are_cut_into_labelled_windows(tmp_path):
    (tmp_path / "i").mkdir(); (tmp_path / "m").mkdir()
    for k in range(6):
        mask = np.zeros((700, 900), np.uint8)
        mask[100:120, 100:300] = 1
        cv2.imwrite(str(tmp_path / "i" / f"{k}.png"), np.full((700, 900, 3), 90, np.uint8))
        cv2.imwrite(str(tmp_path / "m" / f"{k}.png"), mask)
    meta = convert(tmp_path / "i", tmp_path / "m", tmp_path / "out")
    assert all(meta.values())
    first = next(m for m in meta["train"] if m["name"].endswith("_0_0"))
    assert first["defects"] == [{"class": "scratch", "box": [100, 100, 300, 120], "area": 4000}]
    label = (tmp_path / "out/labels/train" / f"{first['name']}.txt").read_text().split()
    assert [float(v) for v in label] == pytest.approx([0, 200 / 512, 110 / 512, 200 / 512, 20 / 512], abs=1e-5)
