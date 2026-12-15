
from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

app = FastAPI(
    title="FaceShield AI",
    description="AI-powered image protection research API",
    version="0.2.0"
)

MAX_FILE_SIZE = 10 * 1024 * 1024

ALLOWED_FORMATS = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp"
}


@app.get("/")
def home():
    return {
        "message": "FaceShield AI backend is running",
        "status": "operational"
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "FaceShield API"
    }


@app.post("/api/image/inspect")
async def inspect_image(file: UploadFile = File(...)):

    contents = await file.read(MAX_FILE_SIZE + 1)

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="No image was uploaded"
        )

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 10 MB limit"
        )

    try:
        with Image.open(BytesIO(contents)) as image:
            image_format = image.format
            width, height = image.size

            if image_format not in ALLOWED_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail="Only JPG, PNG and WebP images are supported"
                )

            image.verify()

        return {
            "status": "success",
            "message": "Image inspected successfully",
            "filename": file.filename,
            "format": image_format,
            "width": width,
            "height": height,
            "size_bytes": len(contents),
            "protection_applied": False
        }

    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image"
        )

    except OSError:
        raise HTTPException(
            status_code=400,
            detail="Unable to read the uploaded image"
        )

    finally:
        await file.close()
