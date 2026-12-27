"""Settings: config.yaml plus the changes saved from the app."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DEFECTVISION_DATA", ROOT / "data"))

# Keep Ultralytics' own settings file inside the project, and stop it installing packages itself.
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

CLASSES = ["scratch", "crack", "dent", "porosity", "inclusion", "corrosion"]
LEVELS = ["minor", "moderate", "severe", "critical"]
METRICS = {"length_mm": ("length", "mm"), "diameter_mm": ("longest side", "mm"), "area_mm2": ("area", "mm²")}
EDITABLE = ("calibration", "severity", "verdict")


def _settings_file() -> Path:
    return DATA_DIR / "settings.json"


def load_config() -> dict:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    if _settings_file().exists():
        saved = json.loads(_settings_file().read_text(encoding="utf-8"))
        for section in EDITABLE:
            for key, value in saved.get(section, {}).items():
                if isinstance(value, dict):
                    cfg[section][key].update(value)
                else:
                    cfg[section][key] = value
    return cfg


def validate_settings(new: dict) -> dict:
    """Return a clean copy of the editable settings, or raise ValueError with a readable message."""
    cfg = copy.deepcopy(load_config())
    mm = _number(new.get("calibration", {}).get("mm_per_pixel", cfg["calibration"]["mm_per_pixel"]), "Scale")
    if not 0.0001 <= mm <= 100:
        raise ValueError("Scale must be between 0.0001 and 100 mm per pixel.")
    severity = {}
    for name in CLASSES:
        limits = new.get("severity", {}).get(name, {}).get("limits", cfg["severity"][name]["limits"])
        if not isinstance(limits, list) or len(limits) != 3:
            raise ValueError(f"{name.capitalize()} needs three limits.")
        limits = [_number(v, name.capitalize()) for v in limits]
        if limits[0] < 0 or limits != sorted(limits):
            raise ValueError(f"{name.capitalize()} limits must go up from moderate to critical.")
        severity[name] = {"limits": limits}
    verdict = new.get("verdict", {})
    fail_at = verdict.get("fail_at", cfg["verdict"]["fail_at"])
    if fail_at not in LEVELS[1:]:
        raise ValueError("The fail level must be moderate, severe or critical.")
    max_moderate = int(_number(verdict.get("max_moderate", cfg["verdict"]["max_moderate"]), "Moderate count"))
    if max_moderate < 0:
        raise ValueError("The moderate count cannot be negative.")
    return {
        "calibration": {"mm_per_pixel": mm},
        "severity": severity,
        "verdict": {"fail_at": fail_at, "max_moderate": max_moderate},
    }


def save_settings(new: dict) -> dict:
    clean = validate_settings(new)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _settings_file().write_text(json.dumps(clean, indent=2), encoding="utf-8")
    return load_config()


def reset_settings() -> dict:
    _settings_file().unlink(missing_ok=True)
    return load_config()


def _number(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a number.") from None
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"{label} must be a number.")
    return number
