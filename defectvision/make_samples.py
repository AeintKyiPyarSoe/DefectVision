"""Write the sample parts shown in the app. Their seeds are far from the training ones, so the models never saw them."""
import cv2

from .config import ROOT
from .synth import make_sample

SAMPLES = [
    ("01-cracked-casting", 77001, "cast", ["crack"], 512),
    ("02-scratched-steel", 77002, "brushed", ["scratch", "scratch"], 512),
    ("03-dented-panel", 77003, "painted", ["dent"], 512),
    ("04-porous-casting", 77004, "machined", ["porosity"], 512),
    ("05-rusted-sheet", 77005, "rolled", ["corrosion", "inclusion"], 512),
    ("06-large-panel", 77006, "rolled", ["crack", "dent", "scratch", "corrosion", "porosity"], 1200),
    ("07-good-part", 77007, "painted", [], 512),
    ("08-galvanised-sheet", 77008, "galvanised", ["scratch", "inclusion"], 512),
    ("09-clean-steel", 77009, "brushed", [], 512),
]


def build(sample):
    name, seed, kind, classes, size = sample
    return make_sample(seed, kind=kind, classes=classes, size=size)


if __name__ == "__main__":
    out = ROOT / "samples"
    out.mkdir(exist_ok=True)
    for sample in SAMPLES:
        img, found, _ = build(sample)
        cv2.imwrite(str(out / f"{sample[0]}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(sample[0], [n for n, _ in found])
