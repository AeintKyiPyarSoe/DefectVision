"""Opens photos safely. Used by the web app and the command line."""
from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image

MAX_BYTES = 30 * 1024 * 1024
MAX_PIXELS = 60_000_000
TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class BadPhoto(ValueError):
    """Cannot be used. `status` is the HTTP answer that fits."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def decode(data: bytes) -> np.ndarray:
    if not data:
        raise BadPhoto(400, "The file is empty.")
    if len(data) > MAX_BYTES:
        raise BadPhoto(413, "The photo is over 30 MB.")
    unreadable = BadPhoto(415, "This file is not a photo the app can read. Use JPG, PNG, BMP, TIFF or WebP.")
    try:  # the size is in the header, so a huge picture is refused before it is unpacked
        with Image.open(io.BytesIO(data)) as im:
            width, height = im.size
    except Image.DecompressionBombError:
        raise BadPhoto(413, "The photo is over 60 megapixels. Crop it or save it smaller.") from None
    except Exception:
        raise unreadable from None
    if width * height > MAX_PIXELS:
        raise BadPhoto(413, "The photo is over 60 megapixels. Crop it or save it smaller.")
    if min(width, height) < 32:
        raise BadPhoto(400, "The photo is too small. It must be at least 32 pixels on each side.")
    try:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        img = None
    if img is None:
        raise unreadable
    return img
