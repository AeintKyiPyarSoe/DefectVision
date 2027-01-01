"""Runs the two exported networks with ONNX Runtime."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import CLASSES

WINDOW = 512  # both networks look at windows of this many pixels


class ModelsMissing(RuntimeError):
    pass


def _session(path: Path):
    import onnxruntime as ort
    if not path.exists():
        raise ModelsMissing(f"Model file missing: {path}. Export the models first (see README).")
    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    classes = session.get_modelmeta().custom_metadata_map.get("classes", "").split(",")
    if classes != CLASSES:
        raise ValueError(f"{path} was trained for {classes}, expected {CLASSES}.")
    return session


def keep_best(rows: np.ndarray, conf: float, iou: float) -> list[tuple[int, float, list[float]]]:
    """Candidates to (type, confidence, [x0, y0, x1, y1]). Of overlapping boxes of one type, the surest stays."""
    scores = rows[:, 4:]
    kind, best = scores.argmax(1), scores.max(1)
    rows, kind, best = rows[best > conf], kind[best > conf], best[best > conf]
    half = rows[:, 2:4] / 2
    boxes = np.concatenate([rows[:, :2] - half, rows[:, :2] + half], 1)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    left, out = list(np.argsort(-best, kind="stable")), []
    while left:
        i = left.pop(0)
        out.append((int(kind[i]), float(best[i]), boxes[i].tolist()))
        rest = np.array(left, int)
        if not len(rest):
            break
        wide = np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0])
        high = np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1])
        shared = wide.clip(0) * high.clip(0)
        left = list(rest[(kind[rest] != kind[i]) | (shared <= iou * (area[i] + area[rest] - shared))])
    return out


class Detector:
    def __init__(self, path: Path):
        self.session = _session(path)

    def __call__(self, view, conf: float, iou: float = 0.5):
        """Boxes in the pixels of `view`, which may have any size."""
        h, w = view.shape[:2]
        k = min(WINDOW / h, WINDOW / w)
        nh, nw = min(WINDOW, max(1, round(h * k))), min(WINDOW, max(1, round(w * k)))
        top, left = (WINDOW - nh) // 2, (WINDOW - nw) // 2
        if (nh, nw) != (h, w):
            view = cv2.resize(view, (nw, nh), interpolation=cv2.INTER_LINEAR)
        window = np.full((WINDOW, WINDOW, 3), 114, np.uint8)
        window[top:top + nh, left:left + nw] = view
        rows = self.session.run(None, {"window": window})[0]
        return [(c, p, [(b[0] - left) / k, (b[1] - top) / k, (b[2] - left) / k, (b[3] - top) / k])
                for c, p, b in keep_best(rows, conf, iou)]


class Segmenter:
    def __init__(self, path: Path):
        self.session = _session(path)

    def __call__(self, window) -> np.ndarray:
        """Probabilities (7, 512, 512) for one 512 x 512 window."""
        return self.session.run(None, {"window": np.ascontiguousarray(window)})[0]
