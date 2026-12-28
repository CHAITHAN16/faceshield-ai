from io import BytesIO

import pytest
from PIL import Image

from backend.services.uploads import UploadValidationError, validate_image_bytes


def encoded_image(image_format="PNG", size=(24, 16)):
    stream = BytesIO()
    Image.new("RGB", size, (10, 20, 30)).save(stream, format=image_format)
    return stream.getvalue()


@pytest.mark.parametrize("image_format", ["JPEG", "PNG", "WEBP"])
def test_accepts_supported_images_and_returns_rgb_pixels(image_format):
    result = validate_image_bytes(encoded_image(image_format))

    assert result.image_format == image_format
    assert result.width == 24
    assert result.height == 16
    assert result.rgb.shape == (16, 24, 3)
    assert result.rgb.dtype.name == "uint8"


@pytest.mark.parametrize(
    ("contents", "status_code", "message"),
    [
        (b"", 400, "No image was uploaded"),
        (b"not an image", 400, "not a valid readable image"),
        (encoded_image("BMP"), 415, "Only JPG, PNG and WebP images are supported"),
        (b"x" * (10 * 1024 * 1024 + 1), 413, "10 MB limit"),
        (encoded_image(size=(5001, 5000)), 413, "dimensions exceed"),
    ],
)
def test_rejects_invalid_or_oversized_images(contents, status_code, message):
    with pytest.raises(UploadValidationError) as error:
        validate_image_bytes(contents)

    assert error.value.status_code == status_code
    assert message in error.value.detail
