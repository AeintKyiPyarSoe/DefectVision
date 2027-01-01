"""OpenCV measurements and photo checks."""
from __future__ import annotations

import cv2
import numpy as np


def check_quality(bgr, cfg: dict) -> dict:
    """Is the photo good enough to trust? Returns the numbers and any warnings."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    bright = float(gray.mean())
    clipped = float(((gray <= 2) | (gray >= 253)).mean())
    warnings = []
    if sharp < cfg["min_sharpness"]:
        warnings.append("The photo looks blurred. Check the focus.")
    if bright < cfg["min_brightness"]:
        warnings.append("The photo is too dark. Add light or raise the exposure.")
    if bright > cfg["max_brightness"]:
        warnings.append("The photo is too bright. Lower the exposure.")
    elif clipped > cfg["max_clipped"]:
        warnings.append("Large areas are pure black or white, so defects there cannot be seen.")
    return {"sharpness": round(sharp, 1), "brightness": round(bright, 1), "clipped": round(clipped, 3),
            "ok": not warnings, "warnings": warnings}


# Zhang-Suen thinning with the lookup table of scikit-image (BSD-3-Clause, see THIRD_PARTY.md), which keeps thin
# diagonal lines at full length. Each neighbour of a pixel has its own bit, and the sum is a place in the table:
# 0 keep the pixel, 1 drop it in the first half step, 2 in the second, 3 in both.
NEIGHBOURS = np.array([[1, 2, 4], [128, 0, 8], [64, 32, 16]], np.float32)
THINNING = np.array([int(c) for c in (
    "0001001300311013000000002020303300000000300000000000000020003022"
    "0000000000000000000000000000000020000000200020003000000030003020"
    "0031001300000001000000000000000131000000000000002000000000000000"
    "2313001300000001000000000000000023010001000000003301000022002000")], np.uint8)


def skeletonize(mask) -> np.ndarray:
    """Thin a shape to lines one pixel wide."""
    m, changed = mask.astype(np.uint8), True
    while changed:
        changed = False
        for table in ((THINNING & 1), (THINNING >> 1)):
            gone = cv2.LUT(cv2.filter2D(m, cv2.CV_8U, NEIGHBOURS, borderType=cv2.BORDER_CONSTANT), table) & m
            if gone.any():
                m, changed = m - gone, True
    return m > 0


def path_length(mask) -> float:
    """Length in pixels of a thin shape, along its longest route (branches are left out)."""
    ys, xs = np.nonzero(mask)
    crop = np.pad(mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1], 1)
    skel = skeletonize(crop)
    pts = np.argwhere(skel)
    if len(pts) < 2:
        return float(max(np.ptp(xs), np.ptp(ys)) + 1)
    index = -np.ones(crop.shape, int)
    index[skel] = np.arange(len(pts))
    nbrs = [[] for _ in pts]
    for i, (y, x) in enumerate(pts):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                j = index[y + dy, x + dx]
                if j >= 0 and j != i:
                    nbrs[i].append((j, 1.4142 if dy and dx else 1.0))

    def farthest(start):
        import heapq
        dist, heap = {start: 0.0}, [(0.0, start)]
        while heap:
            d, i = heapq.heappop(heap)
            if d > dist[i]:
                continue
            for j, w in nbrs[i]:
                if d + w < dist.get(j, 1e18):
                    dist[j] = d + w
                    heapq.heappush(heap, (d + w, j))
        end = max(dist, key=dist.get)
        return end, dist[end], dist

    # Sum over separate pieces.
    total, left = 0.0, set(range(len(pts)))
    while left:
        a, _, reached = farthest(next(iter(left)))
        total += farthest(a)[1] + 1
        left -= set(reached)
    return total


def measure(mask, gray, mm: float) -> dict:
    """Measure one defect mask. `mm` is millimetres per pixel of this mask."""
    m8 = mask.astype(np.uint8)
    ys, xs = np.nonzero(mask)
    area = float(len(xs))
    pts = np.column_stack([xs, ys]).astype(np.int32)
    (_, (w, h), angle) = cv2.minAreaRect(pts)
    major, minor = max(w, h) + 1, min(w, h) + 1
    if w < h:
        angle += 90
    length = max(path_length(mask), major)  # end to end, so gaps in a broken outline still count
    pieces = cv2.connectedComponents(m8)[0] - 1
    y0, y1, x0, x1 = max(0, ys.min() - 12), ys.max() + 13, max(0, xs.min() - 12), xs.max() + 13
    win, g = m8[y0:y1, x0:x1], gray[y0:y1, x0:x1]
    ring = (cv2.dilate(win, np.ones((15, 15), np.uint8)) > 0) & (cv2.dilate(win, np.ones((5, 5), np.uint8)) == 0)
    contrast = abs(float(g[win > 0].mean()) - float(g[ring].mean())) if ring.any() else 0.0
    return {
        "area_mm2": round(area * mm * mm, 3),
        "length_mm": round(length * mm, 2),
        "width_mm": round(area / max(length, 1) * mm, 2),
        "diameter_mm": round(major * mm, 2),
        "minor_mm": round(minor * mm, 2),
        "angle_deg": round(float(angle) % 180, 0),
        "pieces": int(pieces),
        "contrast": round(contrast, 1),
    }


def polygons(mask, scale=1.0) -> list:
    """Outlines of a mask as [[x, y], ...] lists, for drawing in the browser."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in contours:
        c = cv2.approxPolyDP(c, 0.6, True)[:, 0, :].astype(float)
        if len(c) >= 3:
            out.append([[round(x * scale, 1), round(y * scale, 1)] for x, y in c])
    return out


def place_name(cx, cy) -> str:
    """Plain words for a position given as 0..1 fractions."""
    row = "upper" if cy < 1 / 3 else "lower" if cy > 2 / 3 else "middle"
    col = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "centre"
    return "centre" if (row, col) == ("middle", "centre") else f"{row} {col}"
