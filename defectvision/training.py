"""Loads Ultralytics for training and export, with its usage reports switched off. The apps never import it."""
from __future__ import annotations

import os
from pathlib import Path

from .config import ROOT


def ultralytics():
    """Ultralytics decides whether to send usage data while it is being imported, so the choice must be on disk first."""
    folder = ROOT / ".ultralytics"
    folder.mkdir(exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(folder)
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import ultralytics
    from ultralytics.utils import SETTINGS, events
    SETTINGS.update({"sync": False})
    events.events.enabled = False
    return ultralytics


def save_clean(source: Path, out: Path):
    """Copy trained YOLO weights without the folder names of this computer, which Ultralytics stores inside."""
    import torch
    ultralytics()
    ck = torch.load(source, map_location="cpu", weights_only=False)  # our own file, just trained
    model = ck.get("model")
    for args in (ck.get("train_args"), getattr(model, "args", None), getattr(model, "yaml", None), getattr(model, "__dict__", None)):
        if isinstance(args, dict):
            args.update({k: Path(v).name for k, v in args.items() if isinstance(v, str) and ":\\" in v})
    ck.pop("git", None)  # the folder and branch it was trained in
    torch.save(ck, out)
