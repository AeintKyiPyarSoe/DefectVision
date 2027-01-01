"""Inspect photos from the command line: python -m defectvision.cli PHOTO_OR_FOLDER --batch B-12"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import report, store
from .config import SettingsDamaged
from .photo import TYPES, BadPhoto, decode
from .pipeline import Inspector, ModelsMissing


def main():
    for stream in (sys.stdout, sys.stderr):  # Windows would stop at a Thai file name when the output goes to a file
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, help="a photo, or a folder of photos")
    p.add_argument("--batch", default="")
    p.add_argument("--mm-per-pixel", type=float)
    p.add_argument("--reports", type=Path, default=Path("reports"), help="folder for the PDF and CSV files")
    a = p.parse_args()
    if not a.path.exists():
        raise SystemExit(f"Not found: {a.path}")
    if a.mm_per_pixel is not None and not 0.0001 <= a.mm_per_pixel <= 100:
        raise SystemExit("--mm-per-pixel must be between 0.0001 and 100.")
    files = sorted(f for f in a.path.iterdir() if f.suffix.lower() in TYPES) if a.path.is_dir() else [a.path]
    if not files:
        raise SystemExit(f"No photos in {a.path}")
    try:
        inspector = Inspector()
    except (ModelsMissing, SettingsDamaged) as e:
        raise SystemExit(str(e))
    a.reports.mkdir(parents=True, exist_ok=True)
    tally, skipped = {"pass": 0, "review": 0, "fail": 0}, 0
    for f in files:
        try:
            img = decode(f.read_bytes())
        except (BadPhoto, OSError) as e:
            skipped += 1
            print(f"SKIPPED {f.name}: {e}")
            continue
        r = store.save(inspector.inspect(img, mm_per_pixel=a.mm_per_pixel), img, f.stem, a.batch, f.name)
        (a.reports / f"{r['id']}.pdf").write_bytes(report.part_report(r))
        tally[r["verdict"]] += 1
        print(f"{r['verdict'].upper():6s} {f.name}: {report.summary_line(r)}")
    if sum(tally.values()):
        name = "".join(c if c.isalnum() or c in "-_" else "_" for c in a.batch) or "all"
        (a.reports / f"batch-{name}.pdf").write_bytes(report.batch_report(a.batch))
        (a.reports / f"batch-{name}.csv").write_text(store.export_csv(a.batch), encoding="utf-8-sig", newline="")
    print(f"\n{tally['pass']} passed, {tally['review']} to review, {tally['fail']} failed, {skipped} skipped. Reports: {a.reports.resolve()}")
    if skipped:
        raise SystemExit(1)  # so a script that calls this notices that not every part was checked


if __name__ == "__main__":
    main()
