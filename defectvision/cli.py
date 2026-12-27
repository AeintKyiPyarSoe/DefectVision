"""Inspect photos from the command line: python -m defectvision.cli PHOTO_OR_FOLDER --batch B-12"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from . import report, store
from .pipeline import Inspector, ModelsMissing

TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, help="a photo, or a folder of photos")
    p.add_argument("--batch", default="")
    p.add_argument("--mm-per-pixel", type=float)
    p.add_argument("--reports", type=Path, default=Path("reports"), help="folder for the PDF and CSV files")
    a = p.parse_args()
    if not a.path.exists():
        raise SystemExit(f"Not found: {a.path}")
    if a.mm_per_pixel is not None and a.mm_per_pixel <= 0:
        raise SystemExit("--mm-per-pixel must be above zero.")
    files = sorted(f for f in a.path.iterdir() if f.suffix.lower() in TYPES) if a.path.is_dir() else [a.path]
    if not files:
        raise SystemExit(f"No photos in {a.path}")
    try:
        inspector = Inspector()
    except ModelsMissing as e:
        raise SystemExit(str(e))
    a.reports.mkdir(parents=True, exist_ok=True)
    tally = {"pass": 0, "review": 0, "fail": 0}
    for f in files:
        img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR) if f.stat().st_size else None
        if img is None:
            print(f"SKIPPED {f.name}: not a readable photo")
            continue
        r = store.save(inspector.inspect(img, mm_per_pixel=a.mm_per_pixel), img, f.stem, a.batch, f.name)
        (a.reports / f"{r['id']}.pdf").write_bytes(report.part_report(r))
        tally[r["verdict"]] += 1
        print(f"{r['verdict'].upper():6s} {f.name}: {report.summary_line(r)}")
    if sum(tally.values()):
        name = "".join(c if c.isalnum() or c in "-_" else "_" for c in a.batch) or "all"
        (a.reports / f"batch-{name}.pdf").write_bytes(report.batch_report(a.batch))
        (a.reports / f"batch-{name}.csv").write_text(store.export_csv(a.batch), encoding="utf-8-sig", newline="")
    print(f"\n{tally['pass']} passed, {tally['review']} to review, {tally['fail']} failed. Reports: {a.reports.resolve()}")


if __name__ == "__main__":
    main()
