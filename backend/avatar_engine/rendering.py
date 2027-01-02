"""Validation and decode boundary for browser-rendered avatar frames."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


MAX_RENDERED_JPEG_BYTES = 8 * 1024 * 1024
MAX_RENDERED_PIXELS = 1280 * 720 * 4


@dataclass(frozen=True)
class RenderedFrame:
    bgr: np.ndarray
    source_width: int
    source_height: int


def decode_rendered_jpeg(payload: bytes, width: int = 1280, height: int = 720) -> RenderedFrame:
    if not payload or len(payload) > MAX_RENDERED_JPEG_BYTES:
        raise ValueError("Rendered JPEG must be between 1 byte and 8 MiB.")
    if not payload.startswith(b"\xff\xd8"):
        raise ValueError("Virtual-camera frames must be JPEG images.")
    try:
        with Image.open(BytesIO(payload)) as probe:
            if probe.format != "JPEG":
                raise ValueError("Virtual-camera frames must be JPEG images.")
            source_width, source_height = probe.size
            if source_width <= 0 or source_height <= 0 or source_width * source_height > MAX_RENDERED_PIXELS:
                raise ValueError("Rendered JPEG dimensions exceed the safe decode limit.")
            probe.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Rendered frame is not a valid JPEG image.") from exc
    encoded = np.frombuffer(payload, dtype=np.uint8)
    try:
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ValueError("Rendered frame is not a valid JPEG image.") from exc
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Rendered frame is not a valid JPEG image.")
    source_height, source_width = image.shape[:2]
    if source_width * source_height > MAX_RENDERED_PIXELS:
        raise ValueError("Rendered JPEG dimensions exceed the safe decode limit.")
    if source_width != width or source_height != height:
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    return RenderedFrame(image, source_width, source_height)
