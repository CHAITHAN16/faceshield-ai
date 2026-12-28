"""Shared validation and decoding for uploaded raster images."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from fastapi import UploadFile
from PIL import Image, UnidentifiedImageError

MAX_IMAGE_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
IMAGE_MIME_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}


class UploadValidationError(ValueError):
    """A client-correctable image upload error with an HTTP status code."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass(frozen=True)
class ValidatedImage:
    contents: bytes
    image_format: str
    mime_type: str
    width: int
    height: int
    rgb: np.ndarray


def validate_image_bytes(contents: bytes) -> ValidatedImage:
    """Validate an encoded image and return its dimensions and decoded RGB pixels."""
    if not contents:
        raise UploadValidationError(400, "No image was uploaded")
    if len(contents) > MAX_IMAGE_UPLOAD_BYTES:
        raise UploadValidationError(413, "Image exceeds the 10 MB limit")

    try:
        with Image.open(BytesIO(contents)) as source:
            image_format = source.format
            width, height = source.size
            if image_format not in IMAGE_MIME_TYPES:
                raise UploadValidationError(415, "Only JPG, PNG and WebP images are supported")
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise UploadValidationError(413, "Image dimensions exceed the processing limit")
            source.verify()

        with Image.open(BytesIO(contents)) as source:
            rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
    except UploadValidationError:
        raise
    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as exc:
        raise UploadValidationError(400, "Uploaded file is not a valid image") from exc

    return ValidatedImage(
        contents=contents,
        image_format=image_format,
        mime_type=IMAGE_MIME_TYPES[image_format],
        width=width,
        height=height,
        rgb=np.ascontiguousarray(rgb),
    )


async def read_image_upload(upload: UploadFile) -> ValidatedImage:
    """Read at most the configured limit plus one byte, then validate the image."""
    contents = await upload.read(MAX_IMAGE_UPLOAD_BYTES + 1)
    return validate_image_bytes(contents)
