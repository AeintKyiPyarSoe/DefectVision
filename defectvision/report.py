"""PDF inspection reports, for one part or a whole batch."""
from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from . import __version__, store
from .config import CLASSES, LEVELS, load_notice
from .severity import ACTIONS

INK, MUTED, LINE, PALE = (colors.HexColor(c) for c in ("#17212b", "#5a6875", "#cfd6dc", "#f2f4f6"))
VERDICT = {"pass": ("PASS", "#1d7a4c"), "review": ("REVIEW", "#a86200"), "fail": ("FAIL", "#b3261e")}
SEVERITY = {"minor": "#28639a", "moderate": "#a86200", "severe": "#c2410c", "critical": "#9d1458"}
WIDTH = A4[0] - 36 * mm


def _wide_font() -> str | None:
    """A font with Thai and other scripts, for part numbers the built-in PDF fonts cannot show."""
    for path in ("C:/Windows/Fonts/tahoma.ttf", "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf"):
        if Path(path).exists():
            if "Wide" not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont("Wide", path))
            return "Wide"
    return None


def _t(text) -> str:
    text = escape(str(text))
    try:
        text.encode("cp1252")
    except UnicodeEncodeError:
        if font := _wide_font():
            return f'<font name="{font}">{text}</font>'
    return text


def _style(size=9, color=INK, bold=False, **kw):
    kw.setdefault("leading", size * 1.35)
    return ParagraphStyle("s", fontName="Helvetica-Bold" if bold else "Helvetica", fontSize=size, textColor=color, **kw)


BODY, SMALL, HEAD = _style(9), _style(8, MUTED), _style(8, MUTED, True)
H2 = _style(12, INK, True, spaceBefore=12, spaceAfter=5)


def P(text, style=BODY):
    return Paragraph(text, style)


def _picture(image: bytes | np.ndarray, max_w, max_h):
    if isinstance(image, np.ndarray):
        image = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    pic = Image(io.BytesIO(image))
    k = min(max_w / pic.imageWidth, max_h / pic.imageHeight)
    pic.drawWidth, pic.drawHeight = pic.imageWidth * k, pic.imageHeight * k
    return pic


def _grid(rows, widths, extra=()):
    t = Table(rows, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.5, LINE),
        ("BACKGROUND", (0, 0), (-1, 0), PALE), ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5), ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5), *extra]))
    return t


def _banner(title, subtitle, verdict=None):
    cells = [[P(title, _style(17, INK, True)), P(subtitle, SMALL)]]
    widths = [WIDTH]
    style = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (0, 0), 0)]
    if verdict:
        word, color = VERDICT[verdict]
        cells.append(P(word, _style(18, colors.white, True, alignment=1)))
        widths = [WIDTH - 42 * mm, 42 * mm]
        style += [("BACKGROUND", (1, 0), (1, 0), colors.HexColor(color)), ("TOPPADDING", (1, 0), (1, 0), 9),
                  ("BOTTOMPADDING", (1, 0), (1, 0), 11)]
    t = Table([cells], colWidths=widths)
    t.setStyle(TableStyle(style))
    return t


def _facts(pairs, columns=4):
    pairs = pairs + [("", "")] * (-len(pairs) % columns)
    rows = [[[P(k, SMALL), P(_t(v) or ("-" if k else ""), _style(9.5, INK, True))] for k, v in pairs[i:i + columns]]
            for i in range(0, len(pairs), columns)]
    t = Table(rows, colWidths=[WIDTH / columns] * columns)
    t.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LINEABOVE", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, -1), (-1, -1), 0.5, LINE)]))
    return t


def _finish(story, title) -> bytes:
    if notice := load_notice():
        story = [*story, Spacer(1, 8), P(_t(notice), _style(8, colors.HexColor("#a86200"), True))]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, 10 * mm, f"DefectVision {__version__}  |  generated {datetime.now():%d %b %Y %H:%M}")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm - 6, rightMargin=18 * mm - 6,  # the page frame adds 6 pt itself
                      topMargin=15 * mm, bottomMargin=18 * mm,
                      title=title, author="DefectVision").build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


def _sev(level):
    return P(f'<font color="{SEVERITY[level]}"><b>{level.capitalize()}</b></font>')


def _when(iso):
    return datetime.fromisoformat(iso).strftime("%d %b %Y %H:%M")


def summary_line(r) -> str:
    """One plain sentence about the part."""
    if not r["defects"]:
        return "No defects were found on this surface."
    n, tally = len(r["defects"]), {}
    for d in r["defects"]:
        tally[d["type"]] = tally.get(d["type"], 0) + 1
    kinds = ", ".join(f"{c} {k}" for k, c in sorted(tally.items(), key=lambda kv: -kv[1]))
    top = r["defects"][0]
    return (f"{n} defect{'s' if n > 1 else ''} found ({kinds}), covering {r['defect_area_pct']:g}% of the photo. "
            f"The worst is a {top['severity']} {top['type']} at the {top['location']}: {top['reason']}.")


def _size_text(d):
    s = d["sizes"]
    if d["type"] in ("scratch", "crack"):
        return f"{s['length_mm']:g} mm long<br/>{s['width_mm']:g} mm wide"
    if d["type"] == "porosity":
        return f"{s['pieces']} spot{'s' if s['pieces'] != 1 else ''}<br/>{s['area_mm2']:g} mm² total"
    return f"{s['diameter_mm']:g} x {s['minor_mm']:g} mm<br/>{s['area_mm2']:g} mm²"


def part_report(r: dict) -> bytes:
    out = store.folder(r["id"])
    q = r["quality"]
    story = [
        _banner("Surface inspection report", f"Inspection {r['id']}", r["verdict"]), Spacer(1, 7),
        _facts([("Part", r["part"]), ("Batch", r["batch"]), ("Inspected", _when(r["created"])), ("Photo", r["filename"]),
                ("Scale", f"{r['mm_per_pixel']:g} mm per pixel"),
                ("Area in view", f"{r['width'] * r['mm_per_pixel']:.0f} x {r['height'] * r['mm_per_pixel']:.0f} mm"),
                ("Defects", len(r["defects"])), ("Photo check", "Good" if q["ok"] else "Problem found")]),
        Spacer(1, 7), P(_t(summary_line(r)), _style(10)), Spacer(1, 7),
        _picture((out / "overlay.jpg").read_bytes(), WIDTH, 105 * mm),
        P("Why this result", H2), *[P("- " + _t(x)) for x in r["reasons"]],
    ]
    if r["defects"]:
        photo = cv2.imdecode(np.frombuffer((out / "photo.jpg").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        rows = [[P(x, HEAD) for x in ("No.", "Close-up", "Defect", "Severity", "Size", "Position", "Confidence")]]
        for d in r["defects"]:
            x0, y0, x1, y1 = d["box"]
            pad = max(12, int(0.2 * max(x1 - x0, y1 - y0)))
            crop = photo[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
            conf = f"{d['confidence']:.0%}" + (f"<br/><font size=7 color='#a86200'>{_t(d['review_reason'])}</font>" if d["needs_review"] else "")
            rows.append([P(str(d["id"])), _picture(crop, 26 * mm, 20 * mm),
                         [P(f"<b>{d['type'].capitalize()}</b>"), P(_t(d["reason"]), _style(7.5, MUTED))],
                         [_sev(d["severity"]), P(f"{d['score']} / 100", SMALL)], P(_size_text(d)),
                         [P(d["location"].capitalize()), P(f"x {d['x_mm']:g}, y {d['y_mm']:g} mm", SMALL)], P(conf)])
        story += [P("Defects", H2), _grid(rows, [w * mm for w in (9, 30, 38, 19, 27, 28, 23)])]
        story += [P("Suggested next steps", H2)]
        story += [P(f"<b>{k.capitalize()}:</b> {ACTIONS[k]}") for k in dict.fromkeys(d["type"] for d in r["defects"])]
    sign = Table([[P("Checked by", SMALL), P("Decision", SMALL), P("Date", SMALL)]], colWidths=[WIDTH / 3] * 3, rowHeights=[16 * mm])
    sign.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "BOTTOM"), ("LINEBELOW", (0, 0), (-1, -1), 0.6, INK)]))
    story += [Spacer(1, 10), KeepTogether([sign, Spacer(1, 4), P(
        "Sizes come from a flat photo. Depth is not measured. Positions are from the top left corner of the photo.", SMALL)])]
    return _finish(story, f"Inspection {r['id']}")


def batch_report(batch: str) -> bytes:
    s = store.stats(batch)
    items = store.listing(batch=batch)["items"]
    dates = [i["created"] for i in items]
    story = [_banner("Batch inspection report", f"Batch {_t(batch)}" if batch else "All inspections"), Spacer(1, 7),
             _facts([("Parts inspected", s["total"]), ("Passed", s["pass"]), ("To review", s["review"]), ("Failed", s["fail"]),
                     ("Pass rate", f"{s['pass_rate']:g}%"), ("First", _when(min(dates))), ("Last", _when(max(dates)))]),
             P("Defects by type and severity", H2)]
    rows = [[P(x, HEAD) for x in ("Type", *[v.capitalize() for v in LEVELS], "Total")]]
    order = sorted(CLASSES, key=lambda c: -sum(s["by_type"][c].values()))
    for c in order:
        n = s["by_type"][c]
        rows.append([P(c.capitalize()), *[P(str(n[v]) if n[v] else "-") for v in LEVELS], P(f"<b>{sum(n.values())}</b>")])
    story.append(_grid(rows, [WIDTH * 0.25] + [WIDTH * 0.15] * 5))
    # The two types that matter most: worst severity first, then how many.
    top = sorted((c for c in order if sum(s["by_type"][c].values())), key=lambda c: [-s["by_type"][c][v] for v in reversed(LEVELS)])[:2]
    if top:
        story += [P("Suggested next steps", H2)] + [P(f"<b>{c.capitalize()}:</b> {ACTIONS[c]}") for c in top]
    rows = [[P(x, HEAD) for x in ("Part", "Inspected", "Result", "Defects", "Worst", "Inspection")]]
    for i in items:
        word, color = VERDICT[i["verdict"]]
        rows.append([P(_t(i["part"]) or "-"), P(_when(i["created"])), P(f'<font color="{color}"><b>{word.capitalize()}</b></font>'),
                     P(str(i["defects"])), _sev(i["worst"]) if i["worst"] else P("-"), P(i["id"], SMALL)])
    story += [P("Parts", H2), _grid(rows, [WIDTH * k for k in (0.2, 0.2, 0.12, 0.11, 0.13, 0.24)])]
    return _finish(story, f"Batch {batch}" if batch else "All inspections")
