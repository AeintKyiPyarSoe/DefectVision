"""Settings: config.yaml plus the changes saved from the app."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _data_dir() -> Path:
    if os.environ.get("DEFECTVISION_DATA"):
        return Path(os.environ["DEFECTVISION_DATA"])
    if getattr(sys, "frozen", False):  # the installed app: its own folder is replaced by updates
        return Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "DefectVision"
    return ROOT / "data"


DATA_DIR = _data_dir()
SOURCE_URL = "https://github.com/AeintKyiPyarSoe/DefectVision"

CLASSES = ["scratch", "crack", "dent", "porosity", "inclusion", "corrosion"]
LEVELS = ["minor", "moderate", "severe", "critical"]
METRICS = {"length_mm": ("length", "mm"), "diameter_mm": ("longest side", "mm"), "area_mm2": ("area", "mm²")}
EDITABLE = ("calibration", "severity", "verdict")


class SettingsDamaged(RuntimeError):
    pass


def _settings_file() -> Path:
    return DATA_DIR / "settings.json"


def defaults() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))


def load_notice() -> str:
    return defaults()["models"].get("notice") or ""


def load_config() -> dict:
    cfg = defaults()
    if _settings_file().exists():
        try:
            saved = validate_settings(json.loads(_settings_file().read_text(encoding="utf-8")), cfg)
        except (ValueError, AttributeError, OSError) as e:
            # Quietly grading with the example limits would be worse than stopping.
            raise SettingsDamaged(f"Your saved limits cannot be read ({_settings_file()}). "
                                  "Restore the example values on the Limits page, then set yours again.") from e
        for section in EDITABLE:
            for key, value in saved[section].items():
                if isinstance(value, dict):
                    cfg[section][key].update(value)
                else:
                    cfg[section][key] = value
    return cfg


def validate_settings(new: dict, cfg: dict) -> dict:
    """Return a clean copy of the editable settings, or raise ValueError with a readable message.
    Anything left out keeps its value from `cfg`."""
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
    clean = validate_settings(new, load_config())
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    draft = _settings_file().with_suffix(".new")  # written aside first, so a crash cannot leave half a file
    draft.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    draft.replace(_settings_file())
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
