"""The inspector: YOLO finds and names defects, U-Net outlines them, OpenCV measures them, rules grade them."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import CLASSES, ROOT, load_config
from .measure import check_quality, measure, place_name, polygons
from .severity import decide, grade
from .unet import load_unet, to_tensor


class ModelsMissing(RuntimeError):
    pass


def window_starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    n = int(np.ceil((length - overlap) / (tile - overlap)))
    return [int(v) for v in np.linspace(0, length - tile, max(2, n)).round()]


def working_scale(long_side: int, mm: float, inf: dict) -> float:
    """How much to resize a photo so defects appear at the size the models learned, within speed and blur limits."""
    want = min(mm / inf["trained_mm_per_pixel"], inf["max_enlarge"], inf["max_side"] / long_side)
    return 1.0 if 0.97 < want < 1.03 else want


def merge_boxes(boxes: list[dict]) -> list[dict]:
    """Join boxes that mostly cover each other: the same defect seen in two windows, or under two names."""
    boxes = [dict(b, box=list(b["box"])) for b in sorted(boxes, key=lambda b: -b["conf"])]
    changed = True
    while changed:
        changed, kept = False, []
        for b in boxes:
            for k in kept:
                x0, y0 = max(b["box"][0], k["box"][0]), max(b["box"][1], k["box"][1])
                x1, y1 = min(b["box"][2], k["box"][2]), min(b["box"][3], k["box"][3])
                inter = max(0, x1 - x0) * max(0, y1 - y0)
                area = [max(1, (q["box"][2] - q["box"][0]) * (q["box"][3] - q["box"][1])) for q in (b, k)]
                # Different types may overlap (a crack inside a dent), so they must match closely to be joined.
                same = b["type"] == k["type"] and inter / min(area) > 0.5
                twin = b["type"] != k["type"] and inter / (sum(area) - inter) > 0.7
                if same:
                    k["box"] = [min(b["box"][0], k["box"][0]), min(b["box"][1], k["box"][1]),
                                max(b["box"][2], k["box"][2]), max(b["box"][3], k["box"][3])]
                if same or twin:
                    changed = True
                    break
            else:
                kept.append(b)
        boxes = kept
    return boxes


def extent(mask) -> float:
    """Diagonal of the area a mask spans, in pixels."""
    ys, xs = np.nonzero(mask)
    return float(np.hypot(np.ptp(xs) + 1, np.ptp(ys) + 1)) if len(xs) else 0.0


def shape_from_box(b: dict, fg) -> np.ndarray:
    """Best guess at a defect's shape from its box: a line corner to corner if thin, otherwise an oval."""
    x0, y0, x1, y1 = (int(round(v)) for v in b["box"])
    shape = np.zeros(fg.shape, np.uint8)
    if b["type"] in ("scratch", "crack"):
        lines = []
        for start, end in (((x0, y0), (x1, y1)), ((x0, y1), (x1, y0))):
            line = np.zeros(fg.shape, np.uint8)
            cv2.line(line, start, end, 1, 3)
            lines.append(line)
        shape = max(lines, key=lambda m: float(fg[m > 0].mean()))  # the way the faint evidence runs
    else:
        cv2.ellipse(shape, (((x0 + x1) / 2, (y0 + y1) / 2), (max(2, x1 - x0), max(2, y1 - y0)), 0), 1, -1)
    return shape > 0


class Inspector:
    def __init__(self, detector: Path | None = None, segmenter: Path | None = None):
        cfg = load_config()["models"]
        detector, segmenter = Path(detector or ROOT / cfg["detector"]), Path(segmenter or ROOT / cfg["segmenter"])
        for path in (detector, segmenter):
            if not path.exists():
                raise ModelsMissing(f"Model file missing: {path}. Train the models first (see README).")
        from ultralytics import YOLO, settings
        if settings["sync"]:
            settings.update({"sync": False})  # send no usage data
        self.yolo = YOLO(str(detector))
        if list(self.yolo.names.values()) != CLASSES:
            raise ValueError(f"{detector} was trained for {list(self.yolo.names.values())}, expected {CLASSES}.")
        self.unet = load_unet(segmenter).to(memory_format=torch.channels_last)
        self.lock = threading.Lock()  # the models are shared between web requests

    # ----- the two networks -----

    def _tiles(self, img, inf):
        t, h, w = inf["tile"], *img.shape[:2]
        padded = cv2.copyMakeBorder(img, 0, max(0, t - h), 0, max(0, t - w), cv2.BORDER_REPLICATE)
        spots = [(y, x) for y in window_starts(h, t, inf["overlap"]) for x in window_starts(w, t, inf["overlap"])]
        return padded, spots

    def _detect(self, img, inf):
        padded, spots = self._tiles(img, inf)
        t, (h, w), found = inf["tile"], img.shape[:2], []
        views = [(padded[y:y + t, x:x + t], x, y) for y, x in spots]
        if len(spots) > 1:
            views.append((img, 0, 0))  # the whole picture too, for defects longer than one window
        for view, ox, oy in views:
            r = self.yolo.predict(np.ascontiguousarray(view), imgsz=t, conf=inf["detector_conf"], iou=0.5,
                                  device="cpu", verbose=False)[0].boxes
            for box, conf, cls in zip(r.xyxy.tolist(), r.conf.tolist(), r.cls.tolist()):
                x0, y0, x1, y1 = box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy
                x0, x1, y0, y1 = max(0, x0), min(w, x1), max(0, y0), min(h, y1)
                if x1 - x0 >= 2 and y1 - y0 >= 2:
                    found.append({"type": CLASSES[int(cls)], "conf": conf, "box": [x0, y0, x1, y1]})
        return merge_boxes(found)

    @torch.inference_mode()
    def _segment(self, img, inf):
        """Class probabilities (7, H, W). Overlapping windows are blended so no seams show."""
        padded, spots = self._tiles(img, inf)
        t = inf["tile"]
        ramp = np.minimum(np.arange(t) + 1, np.arange(t)[::-1] + 1).clip(max=inf["overlap"] // 2) / (inf["overlap"] // 2)
        weight = torch.from_numpy(np.outer(ramp, ramp).astype(np.float32))
        total = torch.zeros(len(CLASSES) + 1, *padded.shape[:2])
        norm = torch.zeros(padded.shape[:2])
        for y, x in spots:
            p = self.unet(to_tensor(padded[y:y + t, x:x + t]).to(memory_format=torch.channels_last)).softmax(1)[0]
            total[:, y:y + t, x:x + t] += p * weight
            norm[y:y + t, x:x + t] += weight
        return (total / norm).numpy()[:, :img.shape[0], :img.shape[1]]

    # ----- joining them -----

    def _combine(self, boxes, prob, inf):
        fg = 1 - prob[0]
        h, w = fg.shape
        solid = fg > inf["mask_threshold"]
        kind = prob[1:].argmax(0)
        used = np.zeros((h, w), bool)
        found = []
        for b in boxes:
            x0, y0, x1, y1 = b["box"]
            x0, y0 = max(0, int(x0) - 4), max(0, int(y0) - 4)
            x1, y1 = min(w, int(np.ceil(x1)) + 4), min(h, int(np.ceil(y1)) + 4)
            c = CLASSES.index(b["type"])
            inside = solid[y0:y1, x0:x1] & ~used[y0:y1, x0:x1]
            same = inside & (kind[y0:y1, x0:x1] == c)
            pick = same if same.sum() >= 0.4 * max(1, inside.sum()) else inside
            mask = np.zeros((h, w), bool)
            mask[y0:y1, x0:x1] = pick
            why, outlined = "", None
            seen = extent(mask) / max(1.0, float(np.hypot(b["box"][2] - b["box"][0], b["box"][3] - b["box"][1])))
            if mask.sum() < 8:
                mask = shape_from_box(b, fg)
                source, why = "yolo", "The outline model did not see it, so its size is estimated from the box."
            else:
                source = "both"
                if seen < inf["min_outline_share"]:
                    # Grading only the visible piece would make a long defect look harmless.
                    why = "Only part of it was outlined, so its size is estimated from the box."
                votes = np.bincount(kind[mask], minlength=len(CLASSES))
                if not why and votes.argmax() != c and votes.max() > 0.6 * votes.sum():
                    why = f"The two models disagree: {b['type']} or {CLASSES[int(votes.argmax())]}."
                used |= mask
                if seen < inf["min_outline_share"]:
                    outlined = mask if b["conf"] >= inf["review_conf"] else None
                    mask = mask | shape_from_box(b, fg)
            if not why and b["conf"] < inf["review_conf"]:
                why = f"Low confidence ({b['conf']:.0%})."
            found.append({"type": b["type"], "confidence": b["conf"], "source": source, "mask": mask, "review_reason": why,
                          "outlined": outlined})

        # Anything the U-Net is sure about that YOLO missed goes to a person.
        covered = cv2.dilate(used.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        for b in boxes:
            x0, y0, x1, y1 = (int(v) for v in b["box"])
            covered[max(0, y0 - 4):y1 + 5, max(0, x0 - 4):x1 + 5] = True
        for c, name in enumerate(CLASSES):
            layer = (solid & (kind == c) & ~covered).astype(np.uint8)
            if not layer.any():
                continue
            joined = cv2.dilate(layer, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            n, lab = cv2.connectedComponents(joined)
            for k in range(1, n):
                mask = (lab == k) & (layer > 0)
                if mask.sum() < inf["segment_only_min_area"]:
                    continue
                conf = float(fg[mask].mean())
                if conf >= inf["segment_only_conf"]:
                    found.append({"type": name, "confidence": conf, "source": "unet", "mask": mask,
                                  "review_reason": "Only the outline model found it."})
        return found

    # ----- public -----

    def inspect(self, bgr, cfg: dict | None = None, mm_per_pixel: float | None = None) -> dict:
        cfg = cfg or load_config()
        inf = cfg["inference"]
        start = time.perf_counter()
        height, width = bgr.shape[:2]
        mm = float(mm_per_pixel or cfg["calibration"]["mm_per_pixel"])

        scale = working_scale(max(height, width), mm, inf)
        img = bgr if scale == 1.0 else cv2.resize(
            bgr, (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)

        quality = check_quality(img, cfg["quality"])
        off = mm / scale / inf["trained_mm_per_pixel"]  # 1.0 = the models see defects at the size they learned
        if not 0.67 <= off <= 1.5:
            quality["ok"] = False
            quality["warnings"].append(
                "The photo covers too large an area for its scale. Photograph the part in sections." if scale < 1 else
                "The photo shows too little detail for its scale. Move the camera closer.")
        with self.lock:
            boxes = self._detect(img, inf)
            prob = self._segment(img, inf)
        found = self._combine(boxes, prob, inf)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        defects = []
        for f in found:
            sizes = measure(f["mask"], gray, mm / scale)
            graded = grade(f["type"], sizes, cfg["severity"])
            if f.get("outlined") is not None:
                least = grade(f["type"], measure(f["outlined"], gray, mm / scale), cfg["severity"])
                if least["severity"] == graded["severity"]:
                    f["review_reason"] = ""  # the exact size makes no difference, e.g. any crack is severe
            ys, xs = np.nonzero(f["mask"])
            box = [int(xs.min() / scale), int(ys.min() / scale), int(np.ceil((xs.max() + 1) / scale)), int(np.ceil((ys.max() + 1) / scale))]
            cx, cy = float(xs.mean()), float(ys.mean())
            defects.append({
                "type": f["type"], "confidence": round(f["confidence"], 3), "source": f["source"],
                "needs_review": bool(f["review_reason"]), "review_reason": f["review_reason"],
                **graded,
                "sizes": sizes, "box": box, "location": place_name(cx / w, cy / h),
                "x_mm": round(cx / scale * mm, 1), "y_mm": round(cy / scale * mm, 1),
                "polygons": polygons(f["mask"], 1 / scale)})
        defects.sort(key=lambda d: (-d["score"], -d["confidence"]))
        for i, d in enumerate(defects, 1):
            d["id"] = i
        return {
            "width": width, "height": height, "mm_per_pixel": mm, "quality": quality, "defects": defects,
            **decide(defects, quality, cfg),
            "defect_area_pct": round(100 * float(np.any([f["mask"] for f in found], axis=0).mean()) if found else 0.0, 3),
            "seconds": round(time.perf_counter() - start, 2)}


SEVERITY_BGR = {"minor": (190, 140, 40), "moderate": (20, 150, 235), "severe": (30, 80, 225), "critical": (90, 20, 170)}


def draw_overlay(bgr, defects) -> np.ndarray:
    """The photo with outlines, shaded masks and numbers, for reports."""
    out = bgr.copy()
    unit = max(1.0, max(out.shape[:2]) / 700)
    shade = out.copy()
    for d in defects:
        for poly in d["polygons"]:
            cv2.fillPoly(shade, [np.round(poly).astype(np.int32)], SEVERITY_BGR[d["severity"]])
    out = cv2.addWeighted(shade, 0.40, out, 0.60, 0)
    for d in defects:
        color = SEVERITY_BGR[d["severity"]]
        pad = int(4 * unit)
        x0, y0, x1, y1 = d["box"][0] - pad, d["box"][1] - pad, d["box"][2] + pad, d["box"][3] + pad
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(out.shape[1] - 1, x1), min(out.shape[0] - 1, y1)
        cv2.rectangle(out, (x0, y0), (x1, y1), color, max(1, round(1.6 * unit)), cv2.LINE_AA)
        text, font = str(d["id"]), 0.55 * unit
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font, max(1, round(1.5 * unit)))
        top = y0 - th - 2 * pad if y0 - th - 2 * pad >= 0 else y0
        cv2.rectangle(out, (x0, top), (x0 + tw + 2 * pad, top + th + 2 * pad), color, -1)
        cv2.putText(out, text, (x0 + pad, top + th + pad), cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255),
                    max(1, round(1.5 * unit)), cv2.LINE_AA)
    return out
