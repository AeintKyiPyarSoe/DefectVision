"""Saved inspections: one folder of files each, plus a SQLite index for lists and totals."""
from __future__ import annotations

import csv
import io
import json
import shutil
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime
from pathlib import Path

import cv2

from . import config
from .config import CLASSES, LEVELS
from .pipeline import draw_overlay

SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
  id TEXT PRIMARY KEY, created TEXT NOT NULL, part TEXT NOT NULL, batch TEXT NOT NULL,
  verdict TEXT NOT NULL, worst TEXT, score INTEGER NOT NULL, defects INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS defects (
  inspection TEXT NOT NULL REFERENCES inspections(id), type TEXT NOT NULL, severity TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS by_created ON inspections(created);
CREATE INDEX IF NOT EXISTS by_batch ON inspections(batch);
"""


def _db():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(config.DATA_DIR / "inspections.db", timeout=15)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    return closing(db)


def folder(inspection_id: str) -> Path:
    return config.DATA_DIR / "inspections" / inspection_id


def save(result: dict, bgr, part: str, batch: str, filename: str) -> dict:
    now = datetime.now().astimezone()
    iid = now.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    result = {"id": iid, "created": now.isoformat(timespec="seconds"), "part": part, "batch": batch,
              "filename": filename, **result}
    out = folder(iid)
    out.mkdir(parents=True)
    # imencode + write_bytes, because cv2.imwrite cannot write to non-English Windows paths
    (out / "photo.jpg").write_bytes(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
    (out / "overlay.jpg").write_bytes(
        cv2.imencode(".jpg", draw_overlay(bgr, result["defects"]), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
    k = 160 / max(bgr.shape[:2])
    small = cv2.resize(draw_overlay(bgr, result["defects"]), None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else bgr
    (out / "small.jpg").write_bytes(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes())
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    with _db() as db, db:
        db.execute("INSERT INTO inspections VALUES (?,?,?,?,?,?,?,?)",
                   (iid, result["created"], part, batch, result["verdict"], result["worst"], result["max_score"],
                    len(result["defects"])))
        db.executemany("INSERT INTO defects VALUES (?,?,?)",
                       [(iid, d["type"], d["severity"]) for d in result["defects"]])
    return result


def load(iid: str) -> dict | None:
    with _db() as db:  # the id must be one we issued, so it can never be a path from outside
        if not db.execute("SELECT 1 FROM inspections WHERE id=?", (iid,)).fetchone():
            return None
    try:
        return json.loads((folder(iid) / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):  # the files were removed or damaged outside the app
        return None


def delete(iid: str) -> bool:
    """Remove an inspection with its photo."""
    with _db() as db, db:
        if not db.execute("DELETE FROM inspections WHERE id=?", (iid,)).rowcount:
            return False
        db.execute("DELETE FROM defects WHERE inspection=?", (iid,))
    shutil.rmtree(folder(iid), ignore_errors=True)
    return True


def listing(verdict="", batch="", search="", limit=-1, offset=0) -> dict:
    """Newest first. A limit of -1 returns everything."""
    where, args = ["1=1"], []
    if verdict:
        where.append("verdict=?"); args.append(verdict)
    if batch:
        where.append("batch=?"); args.append(batch)
    if search:
        where.append("(instr(lower(part), lower(?)) OR instr(lower(batch), lower(?)))"); args += [search, search]
    sql = " AND ".join(where)
    with _db() as db:
        total = db.execute(f"SELECT count(*) FROM inspections WHERE {sql}", args).fetchone()[0]
        rows = db.execute(f"SELECT * FROM inspections WHERE {sql} ORDER BY created DESC, rowid DESC LIMIT ? OFFSET ?",
                          [*args, limit, offset]).fetchall()
    return {"total": total, "items": [dict(r) for r in rows]}


def batches() -> list[str]:
    with _db() as db:
        return [r[0] for r in db.execute(
            "SELECT batch FROM inspections WHERE batch<>'' GROUP BY batch ORDER BY max(created) DESC")]


def stats(batch="") -> dict:
    cond, args = ("WHERE i.batch=?", [batch]) if batch else ("", [])
    with _db() as db:
        verdicts = dict(db.execute(f"SELECT verdict, count(*) FROM inspections i {cond} GROUP BY verdict", args).fetchall())
        cells = db.execute(f"SELECT d.type, d.severity, count(*) FROM defects d JOIN inspections i ON i.id=d.inspection "
                           f"{cond} GROUP BY d.type, d.severity", args).fetchall()
    table = {c: {s: 0 for s in LEVELS} for c in CLASSES}
    for kind, sev, n in cells:
        table[kind][sev] = n
    total = sum(verdicts.values())
    return {"total": total, **{v: verdicts.get(v, 0) for v in ("pass", "review", "fail")},
            "pass_rate": round(100 * verdicts.get("pass", 0) / total, 1) if total else None, "by_type": table}


def _safe_cell(text: str) -> str:
    """Stop a spreadsheet treating a part number such as =1+1 as a formula."""
    return "'" + text if text[:1] in "=+-@\t\r" else text


def export_csv(batch="") -> str:
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["inspection", "date", "part", "batch", "verdict", "defect", "type", "severity", "score", "confidence",
                "area_mm2", "length_mm", "width_mm", "diameter_mm", "x_mm", "y_mm", "location", "needs_review"])
    for row in reversed(listing(batch=batch)["items"]):
        if (r := load(row["id"])) is None:
            continue
        head = [r["id"], r["created"], _safe_cell(r["part"]), _safe_cell(r["batch"]), r["verdict"]]
        for d in r["defects"] or [None]:
            w.writerow(head + ([""] * 13 if d is None else [
                d["id"], d["type"], d["severity"], d["score"], d["confidence"], d["sizes"]["area_mm2"],
                d["sizes"]["length_mm"], d["sizes"]["width_mm"], d["sizes"]["diameter_mm"], d["x_mm"], d["y_mm"],
                d["location"], "yes" if d["needs_review"] else "no"]))
    return out.getvalue()
