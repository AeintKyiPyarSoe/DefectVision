"""Severity grading and the pass / review / fail decision. Plain rules, so every grade can be explained."""
from __future__ import annotations

from .config import LEVELS, METRICS

ACTIONS = {
    "crack": "Quarantine the part. Confirm the crack depth with dye penetrant or ultrasonic testing.",
    "scratch": "Check the depth with a fingernail or profilometer. Polish or refinish if the drawing allows it.",
    "dent": "Measure the depth with a gauge and check the fit. Look for handling or tooling damage upstream.",
    "porosity": "Section or X-ray a sample from the same batch. Review melt, gas and pouring settings.",
    "inclusion": "Check for loose material. Review raw material cleanliness and rolling or casting filters.",
    "corrosion": "Clean and re-inspect for pitting. Review storage humidity and surface protection.",
}


def grade(kind: str, sizes: dict, rules: dict) -> dict:
    """Grade one defect. Score is 0-100, 25 points per level, interpolated between limits."""
    rule = rules[kind]
    label, unit = METRICS[rule["metric"]]
    value, limits = sizes[rule["metric"]], rule["limits"]
    level = sum(value >= limit for limit in limits)
    low = limits[level - 1] if level else 0.0
    high = limits[level] if level < 3 else max(low, 1e-6) * 2
    part = min(1.0, max(0.0, (value - low) / (high - low))) if high > low else 0.0
    if level == 0:
        reason = f"{label} {value:g} {unit}, under the {limits[0]:g} {unit} moderate limit"
    elif limits[level - 1] == 0:
        reason = f"{label} {value:g} {unit}; any {kind} counts as at least {LEVELS[level]}"
    else:
        reason = f"{label} {value:g} {unit}, over the {limits[level - 1]:g} {unit} {LEVELS[level]} limit"
    return {"severity": LEVELS[level], "score": round(25 * (level + part)), "reason": reason}


def decide(defects: list[dict], quality: dict, cfg: dict) -> dict:
    """Verdict for the part, with the reasons that led to it."""
    rule = cfg["verdict"]
    bar = LEVELS.index(rule["fail_at"])
    failing = [d for d in defects if LEVELS.index(d["severity"]) >= bar]
    sure = [d for d in failing if not d["needs_review"]]
    # Everything from moderate up to the fail level: too many fail the part, any at all needs a look.
    notable = [d for d in defects if d["severity"] != "minor" and d not in failing]
    doubtful = [d for d in defects if d["needs_review"]]
    reasons = []
    if sure:
        verdict = "fail"
        reasons += [f"Defect {d['id']}: {d['severity']} {d['type']}, {d['reason']}." for d in sure]
    elif (count := sum(not d["needs_review"] for d in notable)) > rule["max_moderate"]:
        verdict = "fail"
        reasons.append(f"{count} defects at moderate level or above; the limit is {rule['max_moderate']}.")
    elif notable or doubtful or not quality["ok"]:
        verdict = "review"
        reasons += [f"Defect {d['id']}: {d['severity']} {d['type']}, {d['reason']}." for d in notable if not d["needs_review"]]
        reasons += [f"Defect {d['id']} ({d['type']}): {d['review_reason']}" for d in doubtful]
    else:
        verdict = "pass"
        reasons.append(f"Only minor defects found ({len(defects)})." if defects else "No defects found.")
    if not quality["ok"]:
        reasons += quality["warnings"]
    worst = max(defects, key=lambda d: d["score"], default=None)
    return {"verdict": verdict, "reasons": reasons,
            "worst": worst["severity"] if worst else None, "max_score": worst["score"] if worst else 0}
