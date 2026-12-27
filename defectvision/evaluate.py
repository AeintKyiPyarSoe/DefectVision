"""Score the whole inspection pipeline (not just each network) on labelled pictures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .config import CLASSES, LEVELS, ROOT, load_config
from .measure import measure
from .pipeline import Inspector
from .severity import grade


def box_iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0, w) * max(0, h)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def match(truth, found, need=0.5):
    """Pair each true defect with at most one finding, best overlap first. Types are ignored here."""
    pairs = sorted(((box_iou(t["box"], f["box"]), i, j) for i, t in enumerate(truth) for j, f in enumerate(found)), reverse=True)
    out, used_t, used_f = [], set(), set()
    for iou, i, j in pairs:
        if iou >= need and i not in used_t and j not in used_f:
            out.append((i, j)); used_t.add(i); used_f.add(j)
    return out


def score_split(inspector, data: Path, split: str) -> dict:
    cfg = load_config()
    mm = cfg["calibration"]["mm_per_pixel"]
    meta = json.loads((data / "meta.json").read_text())[split]
    n = {c: dict(true=0, found=0, right=0, dice=[], level=0, near=0) for c in CLASSES}
    clean = clean_flagged = bad = bad_passed = serious = serious_passed = serious_failed = 0
    seconds = []
    for item in meta:
        img = cv2.imread(str(data / "images" / split / f"{item['name']}.jpg"))
        index = cv2.imread(str(data / "masks" / split / f"{item['name']}.png"), cv2.IMREAD_GRAYSCALE)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        r = inspector.inspect(img, cfg)
        seconds.append(r["seconds"])
        levels = []
        for t in item["defects"]:
            x0, y0, x1, y1 = t["box"]
            t["mask"] = np.zeros(gray.shape, bool)
            t["mask"][y0:y1, x0:x1] = index[y0:y1, x0:x1] == CLASSES.index(t["class"]) + 1
            t["level"] = grade(t["class"], measure(t["mask"], gray, mm), cfg["severity"])["severity"]
            levels.append(t["level"])
            n[t["class"]]["true"] += 1
        for f in r["defects"]:
            n[f["type"]]["found"] += 1
        for i, j in match(item["defects"], r["defects"]):
            t, f = item["defects"][i], r["defects"][j]
            if t["class"] != f["type"]:
                continue
            m = np.zeros(gray.shape, np.uint8)
            cv2.fillPoly(m, [np.round(p).astype(np.int32) for p in f["polygons"]], 1)
            s = n[t["class"]]
            s["right"] += 1
            s["dice"].append(2 * (m.astype(bool) & t["mask"]).sum() / (m.sum() + t["mask"].sum()))
            gap = abs(LEVELS.index(t["level"]) - LEVELS.index(f["severity"]))
            s["level"] += gap == 0
            s["near"] += gap <= 1
        if item["defects"]:
            bad += 1
            bad_passed += not r["defects"]
        else:
            clean += 1
            clean_flagged += bool(r["defects"])
        if any(LEVELS.index(v) >= 2 for v in levels):
            serious += 1
            serious_passed += r["verdict"] == "pass"
            serious_failed += r["verdict"] == "fail"

    def rates(s):
        right = max(s["right"], 1)
        return {"true": s["true"], "recall": round(s["right"] / max(s["true"], 1), 3),
                "precision": round(s["right"] / max(s["found"], 1), 3),
                "dice": round(float(np.mean(s["dice"])), 3) if s["dice"] else None,
                "severity_exact": round(s["level"] / right, 3), "severity_within_one": round(s["near"] / right, 3)}

    every = dict(dice=sum((s["dice"] for s in n.values()), []),
                 **{k: sum(s[k] for s in n.values()) for k in ("true", "found", "right", "level", "near")})
    return {"images": len(meta), "types": {c: rates(s) for c, s in n.items()}, "all": rates(every),
            "clean_images": clean, "clean_images_flagged": clean_flagged,
            "defective_images": bad, "defective_images_with_nothing_found": bad_passed,
            "images_with_severe_defect": serious, "severe_images_passed": serious_passed, "severe_images_failed": serious_failed,
            "median_seconds": round(float(np.median(seconds)), 2)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "datasets" / "synthetic")
    p.add_argument("--splits", nargs="+", default=["test", "stress"])
    p.add_argument("--out", type=Path, default=ROOT / "models" / "metrics.json")
    a = p.parse_args()
    inspector, results = Inspector(), {}
    for split in a.splits:
        r = results[split] = score_split(inspector, a.data, split)
        print(f"\n{split}: {r['images']} images, {r['median_seconds']} s each")
        print(f"{'':11s}{'true':>6s}{'recall':>8s}{'precis.':>8s}{'dice':>7s}{'level ok':>9s}{'±1':>6s}")
        for name, s in [*r["types"].items(), ("ALL", r["all"])]:
            print(f"{name:11s}{s['true']:6d}{s['recall']:8.2f}{s['precision']:8.2f}{s['dice'] or 0:7.2f}{s['severity_exact']:9.2f}{s['severity_within_one']:6.2f}")
        print(f"clean images flagged: {r['clean_images_flagged']}/{r['clean_images']}   defective images with nothing found: "
              f"{r['defective_images_with_nothing_found']}/{r['defective_images']}   severe parts failed / passed: "
              f"{r['severe_images_failed']} / {r['severe_images_passed']} of {r['images_with_severe_defect']}")
    a.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
