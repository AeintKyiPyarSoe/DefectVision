"""Synthetic training data: metal surfaces with defects and pixel-exact masks.

Dents and scratches are carved into a height map and lit from a random side, so they
show the bright and dark edges a real raking light gives. Normal features that are easily
mistaken for defects (drilled holes, stamped text, oil marks, dust) are drawn too and
left unlabelled, so the models learn to ignore them.
"""
from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .config import CLASSES, ROOT

SIZE = 512
SURFACES = ["brushed", "cast", "painted", "rolled", "machined"]
UNSEEN_SURFACE = "galvanised"  # only ever used in the "stress" split


# ---------- noise and surfaces ----------

def smooth_noise(rng, size, cell, octaves=1):
    """Value noise scaled to mean 0, std 1. `cell` is the feature size in pixels."""
    out, amp = np.zeros((size, size), np.float32), 1.0
    for _ in range(octaves):
        n = max(2, int(size / cell) + 2)
        grid = rng.standard_normal((n, n)).astype(np.float32)
        out += amp * cv2.resize(grid, (size, size), interpolation=cv2.INTER_CUBIC)
        cell, amp = max(1.0, cell / 2), amp / 2
    return (out - out.mean()) / (out.std() + 1e-6)


def brushed_noise(rng, size, angle, length):
    big = int(size * 1.5)
    n = cv2.GaussianBlur(rng.standard_normal((big, big)).astype(np.float32), (0, 0), sigmaX=length, sigmaY=0.6)
    m = cv2.getRotationMatrix2D((big / 2, big / 2), angle, 1.0)
    n = cv2.warpAffine(n, m, (big, big), borderMode=cv2.BORDER_REFLECT)
    o = (big - size) // 2
    n = n[o:o + size, o:o + size]
    return (n - n.mean()) / (n.std() + 1e-6)


def make_surface(rng, kind, size=SIZE):
    """Return (albedo HxWx3 in 0..255, height map)."""
    tone = rng.uniform(95, 185)
    color = np.array([1.0, 1.0, 1.0]) + rng.uniform(-0.04, 0.04, 3)
    height = np.zeros((size, size), np.float32)
    if kind == "brushed":
        g = tone + brushed_noise(rng, size, rng.uniform(0, 180), rng.uniform(15, 60)) * rng.uniform(4, 11)
    elif kind == "cast":
        g = tone * 0.85 + smooth_noise(rng, size, rng.uniform(5, 12), 3) * rng.uniform(5, 11)
        height += smooth_noise(rng, size, rng.uniform(5, 10), 2) * rng.uniform(0.15, 0.4)
    elif kind == "painted":
        hue = np.array([[[rng.integers(0, 180), rng.integers(20, 170), 255]]], np.uint8)
        color = cv2.cvtColor(hue, cv2.COLOR_HSV2BGR)[0, 0] / 255.0
        g = tone + smooth_noise(rng, size, 5, 1) * rng.uniform(0.8, 2.5)
        height += smooth_noise(rng, size, rng.uniform(8, 16), 1) * rng.uniform(0.05, 0.18)
    elif kind == "rolled":
        g = tone * 0.8 + smooth_noise(rng, size, rng.uniform(60, 140), 3) * rng.uniform(4, 11)
        g = g + brushed_noise(rng, size, rng.choice([0, 90]), 25) * rng.uniform(2, 5)
    elif kind == "machined":
        cy, cx = rng.uniform(-0.6, 1.6, 2) * size
        yy, xx = np.mgrid[:size, :size].astype(np.float32)
        r = np.hypot(yy - cy, xx - cx) + smooth_noise(rng, size, 90) * 0.8
        g = tone + np.sin(r * 2 * np.pi / rng.uniform(4, 11)) * rng.uniform(3, 10)
        g = g + smooth_noise(rng, size, 2) * 3
    elif kind == "galvanised":
        pts = rng.uniform(0, size, (int(rng.integers(120, 320)), 2)).astype(np.float32)
        yy, xx = np.mgrid[:size:2, :size:2].astype(np.float32)
        d = (yy[..., None] - pts[:, 0]) ** 2 + (xx[..., None] - pts[:, 1]) ** 2
        cells = rng.normal(0, rng.uniform(6, 13), len(pts))[d.argmin(-1)].astype(np.float32)
        g = tone + cv2.resize(cells, (size, size), interpolation=cv2.INTER_LINEAR) + smooth_noise(rng, size, 2) * 2.5
    else:
        raise ValueError(kind)
    return np.clip(g[..., None] * color[None, None], 5, 250).astype(np.float32), height


# ---------- defects ----------
# Each function edits albedo and height in place and returns the defect's boolean mask.

def _stroke(points, widths, size):
    """Anti-aliased stroke with a width that changes along the path, 0..1."""
    canvas = np.zeros((size * 2, size * 2), np.uint8)
    pts = np.round(points * 2).astype(int)
    for a, b, w in zip(pts[:-1], pts[1:], widths):
        cv2.line(canvas, tuple(map(int, a)), tuple(map(int, b)), 255, max(1, int(round(w * 2))), cv2.LINE_AA)
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def add_scratch(rng, albedo, height):
    size = albedo.shape[0]
    length = rng.uniform(40, 420) if rng.random() < 0.8 else rng.uniform(25, 60)
    ang = rng.uniform(0, 2 * np.pi)
    c = rng.uniform(0.1, 0.9, 2) * size
    d = np.array([np.cos(ang), np.sin(ang)])
    n = np.array([-d[1], d[0]])
    t = np.linspace(-0.5, 0.5, 60)
    bend = rng.normal(0, 0.10) * length
    pts = c + np.outer(t * length, d) + np.outer((0.25 - t ** 2) * 4 * bend, n)
    pts += np.outer(np.cumsum(rng.normal(0, 0.12, 60)), n)
    width = rng.uniform(1.0, 3.4)
    a = _stroke(pts, width * np.clip(1.25 - np.abs(t) * 1.6, 0.45, 1), size)
    height -= cv2.GaussianBlur(a, (0, 0), 0.8) * rng.uniform(0.6, 1.8)
    shade = rng.uniform(18, 65) * (1 if rng.random() < 0.7 else -1)
    albedo += (a * shade)[..., None]
    return a > 0.35


def add_crack(rng, albedo, height):
    size = albedo.shape[0]

    def walk(start, ang, steps, w0):
        pts, widths, p, base = [start], [], np.array(start, float), ang
        for i in range(steps):
            ang = base + rng.normal(0, 0.55)
            base += rng.normal(0, 0.07)
            p = p + np.array([np.cos(ang), np.sin(ang)]) * rng.uniform(3, 8)
            pts.append(p.copy())
            widths.append(max(0.8, w0 * (1 - 0.7 * i / steps) * rng.uniform(0.6, 1.35)))
        return np.array(pts), widths, base

    steps = int(rng.integers(8, 55))
    ang = rng.uniform(0, 2 * np.pi)
    start = rng.uniform(0.15, 0.85, 2) * size
    w0 = rng.uniform(1.4, 4.0)
    pts, widths, _ = walk(start, ang, steps, w0)
    a = _stroke(pts, widths, size)
    for _ in range(int(rng.integers(0, 4))):
        k = int(rng.integers(1, len(pts) - 1))
        branch_ang = np.arctan2(*(pts[k + 1] - pts[k])[::-1]) + rng.choice([-1, 1]) * rng.uniform(0.4, 1.1)
        bp, bw, _ = walk(pts[k], branch_ang, max(3, int(steps * rng.uniform(0.15, 0.45))), widths[k] * 0.7)
        a = np.maximum(a, _stroke(bp, bw, size))
    height -= cv2.GaussianBlur(a, (0, 0), 0.7) * rng.uniform(0.3, 1.0)
    albedo *= (1 - a * rng.uniform(0.5, 0.88))[..., None]
    return a > 0.35


def _blob(rng, size, centre, rx, ry, ang, rough):
    """Signed field: 1 at the centre, 0 on the irregular edge, negative outside."""
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    dx, dy = xx - centre[0], yy - centre[1]
    u = (dx * np.cos(ang) + dy * np.sin(ang)) / rx
    v = (-dx * np.sin(ang) + dy * np.cos(ang)) / ry
    return 1 - np.hypot(u, v) + smooth_noise(rng, size, max(4.0, min(rx, ry) * 0.7), 3) * rough


def _largest(mask):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return lab == 1 + stats[1:, cv2.CC_STAT_AREA].argmax() if n > 1 else mask


def add_dent(rng, albedo, height):
    size = albedo.shape[0]
    rx = rng.uniform(13, 70)
    ry = rx * rng.uniform(0.6, 1.0)
    f = np.clip(_blob(rng, size, rng.uniform(0.12, 0.88, 2) * size, rx, ry, rng.uniform(0, np.pi), 0.04), 0, 1)
    depth = rx * rng.uniform(0.16, 0.42)
    bowl = f * f * (3 - 2 * f)
    height -= bowl * depth
    albedo *= (1 - bowl * rng.uniform(0, 0.12))[..., None]
    return _largest(f > 0.08)


def add_porosity(rng, albedo, height):
    size = albedo.shape[0]
    c = rng.uniform(0.15, 0.85, 2) * size
    spread = rng.uniform(10, 45)
    a = np.zeros((size, size), np.float32)
    for _ in range(int(rng.integers(4, 26))):
        p = c + rng.normal(0, spread / 1.8, 2)
        r = rng.uniform(1.4, 5.5)
        axes = (max(2, int(r * 8)), max(2, int(r * 8 * rng.uniform(0.7, 1))))
        layer = np.zeros((size, size), np.uint8)
        cv2.ellipse(layer, tuple(int(v * 8) for v in p), axes, rng.uniform(0, 180), 0, 360, 255, -1, cv2.LINE_AA, 3)
        a = np.maximum(a, layer.astype(np.float32) / 255)
    height -= cv2.GaussianBlur(a, (0, 0), 1.0) * rng.uniform(1.0, 2.5)
    albedo *= (1 - a * rng.uniform(0.4, 0.75))[..., None]
    return a > 0.4


def add_inclusion(rng, albedo, height):
    size = albedo.shape[0]
    rx = rng.uniform(6, 26)
    f = _blob(rng, size, rng.uniform(0.1, 0.9, 2) * size, rx, max(4, rx * rng.uniform(0.3, 0.8)),
              rng.uniform(0, np.pi), 0.13)
    core = _largest(f > 0)
    a = cv2.GaussianBlur(core.astype(np.float32), (0, 0), 0.8)[..., None]
    tone = np.array([1.0, 1.02, 1.05]) * rng.uniform(25, 75)
    albedo[:] = albedo * (1 - a * 0.88) + a * 0.88 * (tone + smooth_noise(rng, size, 4)[..., None] * 9)
    return core


def add_corrosion(rng, albedo, height):
    size = albedo.shape[0]
    rx = rng.uniform(18, 85)
    f = _blob(rng, size, rng.uniform(0.12, 0.88, 2) * size, rx, rx * rng.uniform(0.5, 1), rng.uniform(0, np.pi), 0.22)
    core = _largest(f > 0.02)
    core = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    a = cv2.GaussianBlur(core.astype(np.float32), (0, 0), 1.6)
    a = a * np.clip(0.55 + f * 0.7, 0.45, 0.95)
    rust = np.array([rng.uniform(25, 55), rng.uniform(55, 95), rng.uniform(110, 165)])
    tex = 1 + smooth_noise(rng, size, 7, 3)[..., None] * 0.20
    albedo[:] = albedo * (1 - a[..., None]) + a[..., None] * rust * tex
    height += a * smooth_noise(rng, size, 5, 2) * 0.5
    return core


ADDERS = dict(scratch=add_scratch, crack=add_crack, dent=add_dent, porosity=add_porosity,
              inclusion=add_inclusion, corrosion=add_corrosion)


# ---------- normal features that must not be reported ----------

def add_hole(rng, albedo, height, taken):
    size = albedo.shape[0]
    r = int(rng.integers(13, 34))
    c = tuple(int(v) for v in rng.uniform(0.08, 0.92, 2) * size)
    layer, ring = np.zeros((size, size), np.uint8), np.zeros((size, size), np.uint8)
    cv2.circle(layer, c, r, 255, -1, cv2.LINE_AA)
    cv2.circle(ring, c, r + 2, 255, 3, cv2.LINE_AA)
    albedo += (ring / 255.0 * rng.uniform(20, 55))[..., None]
    a = (layer / 255.0)[..., None]
    albedo[:] = albedo * (1 - a) + a * rng.uniform(8, 35)
    taken |= cv2.dilate(layer, np.ones((13, 13), np.uint8)) > 0


def add_text(rng, albedo, height, taken):
    size = albedo.shape[0]
    text = "".join(rng.choice(list("ABCDEFGHKLMNPRSTX0123456789-"), int(rng.integers(3, 9))))
    layer = np.zeros((size, size), np.uint8)
    org = (int(rng.uniform(0.03, 0.55) * size), int(rng.uniform(0.1, 0.95) * size))
    cv2.putText(layer, text, org, cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.6, 1.5), 255, int(rng.integers(1, 4)), cv2.LINE_AA)
    a = layer.astype(np.float32) / 255
    if rng.random() < 0.5:
        height -= a * rng.uniform(0.8, 1.6)
    else:
        albedo += (a * rng.choice([-1, 1]) * rng.uniform(35, 70))[..., None]
    taken |= cv2.dilate(layer, np.ones((11, 11), np.uint8)) > 0


def add_oil(rng, albedo):
    size = albedo.shape[0]
    f = np.clip(_blob(rng, size, rng.uniform(0, 1, 2) * size, rng.uniform(50, 160), rng.uniform(40, 120), 0, 0.15), 0, 1)
    albedo *= (1 - cv2.GaussianBlur(f, (0, 0), 9) * rng.uniform(0.08, 0.25))[..., None]


def add_dust(rng, albedo):
    size = albedo.shape[0]
    for _ in range(int(rng.integers(3, 25))):
        x, y = rng.integers(0, size, 2)
        albedo[y, x] = np.clip(albedo[y, x] + rng.uniform(-45, 45), 5, 250)


# ---------- whole image ----------

def make_sample(seed, kind=None, classes=None, clean=False, hard=False, size=SIZE):
    """Build one picture. Returns (BGR uint8, [(class name, bool mask), ...], surface kind)."""
    rng = np.random.default_rng(seed)
    kind = kind or str(rng.choice(SURFACES))
    albedo, height = make_surface(rng, kind, size)
    taken = np.zeros((size, size), bool)

    part = np.ones((size, size), bool)
    if rng.random() < 0.25:  # the edge of the part is in view
        x0, y0 = (int(v) for v in rng.integers(0, 60, 2))
        x1, y1 = (int(size - v) for v in rng.integers(0, 60, 2))
        part[:] = False
        part[y0:y1, x0:x1] = True
        taken |= ~cv2.erode(part.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)

    if rng.random() < 0.30:
        for _ in range(int(rng.integers(1, 4))):
            add_hole(rng, albedo, height, taken)
    if rng.random() < 0.20:
        add_text(rng, albedo, height, taken)
    if rng.random() < 0.30:
        add_oil(rng, albedo)
    if rng.random() < 0.40:
        add_dust(rng, albedo)

    found = []
    if classes is None:
        count = 0 if clean else int(rng.choice([1, 2, 3, 4], p=[0.35, 0.35, 0.2, 0.1]))
        classes = [str(c) for c in rng.choice(CLASSES, count)]
    for name in classes:
        for _ in range(12):  # try places until it lands on free surface
            a, h = albedo.copy(), height.copy()
            mask = ADDERS[name](rng, a, h)
            if mask.sum() < 25 or (mask & taken).any():
                continue
            albedo, height = a, h
            found.append((name, mask))
            taken |= cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            break

    # Light the surface from a random side.
    gx, gy = cv2.Sobel(height, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(height, cv2.CV_32F, 0, 1, scale=1 / 8)
    az, slope = rng.uniform(0, 2 * np.pi), rng.uniform(0.55, 1.1)
    light = 1 + (-gx * np.cos(az) - gy * np.sin(az)) * slope
    yy, xx = np.mgrid[:size, :size].astype(np.float32) / size - 0.5
    fall = rng.uniform(0, 2 * np.pi)
    light = light * (1 + (xx * np.cos(fall) + yy * np.sin(fall)) * rng.uniform(0, 0.55))
    light = light * (1 - (xx ** 2 + yy ** 2) * rng.uniform(0, 0.5))
    img = albedo * np.clip(light, 0.15, 2.2)[..., None] * rng.uniform(0.75, 1.2)
    img[~part] = rng.uniform(8, 60)

    # Camera: blur, mono sensor, noise.
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), rng.uniform(0.3, 1.5 if hard else 1.0))
    if rng.random() < 0.40:
        img = np.repeat(cv2.cvtColor(np.clip(img, 0, 255), cv2.COLOR_BGR2GRAY)[..., None], 3, axis=2)
    img = img + rng.standard_normal((size, size, 1)) * rng.uniform(1, 11 if hard else 6)
    return np.clip(img, 0, 255).astype(np.uint8), found, kind


def _write(job):
    out, split, i, seed = job
    rng = np.random.default_rng(seed + 7)
    kind = UNSEEN_SURFACE if split == "stress" else None
    img, found, kind = make_sample(seed, kind=kind, clean=rng.random() < 0.18, hard=split == "stress")
    name = f"{split}_{i:05d}"
    cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 94])
    index = np.zeros(img.shape[:2], np.uint8)
    lines, items = [], []
    for k, (cls, mask) in enumerate(found):
        c = CLASSES.index(cls)
        index[mask] = c + 1
        ys, xs = np.nonzero(mask)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        lines.append(f"{c} {(x0+x1)/2/SIZE:.6f} {(y0+y1)/2/SIZE:.6f} {(x1-x0)/SIZE:.6f} {(y1-y0)/SIZE:.6f}")
        items.append({"class": cls, "box": [int(x0), int(y0), int(x1), int(y1)], "area": int(mask.sum())})
    (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines))
    cv2.imwrite(str(out / "masks" / split / f"{name}.png"), index)
    return split, {"name": name, "surface": kind, "defects": items}


def build(out: Path, counts: dict[str, int], seed=2026, workers=8):
    if out.exists():
        if not (out / "data.yaml").exists() and any(out.iterdir()):
            raise SystemExit(f"{out} is not a dataset folder made by this script, so it was left alone.")
        shutil.rmtree(out)
    jobs = []
    for s, (split, n) in enumerate(counts.items()):
        for d in ("images", "labels", "masks"):
            (out / d / split).mkdir(parents=True, exist_ok=True)
        jobs += [(out, split, i, seed * 1_000_000 + s * 100_000 + i) for i in range(n)]
    meta = {s: [] for s in counts}
    with ProcessPoolExecutor(workers) as pool:
        for split, item in pool.map(_write, jobs, chunksize=8):
            meta[split].append(item)
    (out / "meta.json").write_text(json.dumps(meta))
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate the synthetic defect dataset.")
    p.add_argument("--out", type=Path, default=ROOT / "datasets" / "synthetic")
    p.add_argument("--train", type=int, default=2000)
    p.add_argument("--val", type=int, default=250)
    p.add_argument("--test", type=int, default=300)
    p.add_argument("--stress", type=int, default=150, help="images on a surface never used in training")
    p.add_argument("--seed", type=int, default=2026)
    a = p.parse_args()
    meta = build(a.out, {"train": a.train, "val": a.val, "test": a.test, "stress": a.stress}, a.seed)
    for split, items in meta.items():
        tally = {c: sum(d["class"] == c for i in items for d in i["defects"]) for c in CLASSES}
        print(f"{split:7s} {len(items):5d} images  {tally}")
