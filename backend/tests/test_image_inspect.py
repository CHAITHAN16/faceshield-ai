from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import MAX_FILE_SIZE, app


client = TestClient(app)


def make_image(image_format: str, size: tuple[int, int] = (7, 5)) -> bytes:
    image = Image.new("RGB", size, color=(120, 40, 200))
    output = BytesIO()
    image.save(output, format=image_format)
    return output.getvalue()


@pytest.mark.parametrize(
    ("image_format", "content_type"),
    [("JPEG", "image/jpeg"), ("PNG", "image/png"), ("WEBP", "image/webp")],
)
def test_inspects_supported_images(image_format: str, content_type: str) -> None:
    contents = make_image(image_format)
    response = client.post(
        "/api/image/inspect",
        files={"file": ("generated-image", contents, content_type)},
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "success",
        "message": "Image inspected successfully",
        "filename": "generated-image",
        "format": image_format,
        "width": 7,
        "height": 5,
        "size_bytes": len(contents),
        "protection_applied": False,
    }


def test_rejects_empty_upload() -> None:
    response = client.post(
        "/api/image/inspect", files={"file": ("empty.png", b"", "image/png")}
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "No image was uploaded"


def test_rejects_invalid_image_file() -> None:
    response = client.post(
        "/api/image/inspect",
        files={"file": ("not-an-image.png", b"not an image", "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is not a valid image"


def test_rejects_unsupported_image_format() -> None:
    contents = make_image("BMP")
    response = client.post(
        "/api/image/inspect",
        files={"file": ("generated.bmp", contents, "image/bmp")},
    )

    assert response.status_code == 415
    assert response.json()["detail"] == "Only JPG, PNG and WebP images are supported"


def test_rejects_upload_over_10_mib() -> None:
    response = client.post(
        "/api/image/inspect",
        files={
            "file": (
                "large.png",
                b"x" * (MAX_FILE_SIZE + 1),
                "image/png",
            )
        },
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "Image exceeds the 10 MB limit"
