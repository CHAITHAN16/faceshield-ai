
from io import BytesIO
import base64

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from backend.services.face_detection import FaceDetectionError, detect_faces

app = FastAPI(
    title="FaceShield AI",
    description="AI-powered image protection research API",
    version="0.2.0"
)

MAX_FILE_SIZE = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000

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
            if width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="Image dimensions exceed the processing limit")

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


@app.post("/api/face/detect")
async def detect_image_faces(file: UploadFile = File(...)):
    contents = await file.read(MAX_FILE_SIZE + 1)
    try:
        if not contents:
            raise HTTPException(status_code=400, detail="No image was uploaded")
        if len(contents) > MAX_FILE_SIZE:
            raise HTTPException(status_code=413, detail="Image exceeds the 10 MB limit")
        try:
            with Image.open(BytesIO(contents)) as source:
                if source.format not in ALLOWED_FORMATS:
                    raise HTTPException(status_code=415, detail="Only JPG, PNG and WebP images are supported")
                source.verify()
            with Image.open(BytesIO(contents)) as source:
                image = np.asarray(source.convert("RGB"), dtype=np.uint8)
        except HTTPException:
            raise
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid readable image")

        height, width = image.shape[:2]
        if width * height > MAX_IMAGE_PIXELS:
            raise HTTPException(status_code=413, detail="Image dimensions exceed the processing limit")
        try:
            faces = detect_faces(image)
        except FaceDetectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # Return a small, useful set of normalized and pixel landmark coordinates;
        # the complete mesh remains internal and is used for alignment.
        landmark_indices = {"left_eye": 33, "right_eye": 263, "nose_tip": 1, "mouth_left": 61, "mouth_right": 291, "chin": 152}
        results = []
        for index, face in enumerate(faces):
            x0, y0, x1, y1 = face.bounding_box
            landmarks = {
                name: {
                    "normalized": {"x": face.landmarks[i][0], "y": face.landmarks[i][1]},
                    "pixel": {"x": round(face.landmarks[i][0] * width, 2), "y": round(face.landmarks[i][1] * height, 2)},
                }
                for name, i in landmark_indices.items()
            }
            crop_buffer = BytesIO()
            Image.fromarray(face.aligned_crop, mode="RGB").save(crop_buffer, format="JPEG", quality=92)
            results.append({
                "index": index,
                "bounding_box": {"pixel": {"x_min": x0, "y_min": y0, "x_max": x1, "y_max": y1}, "normalized": {"x_min": face.normalized_box[0], "y_min": face.normalized_box[1], "x_max": face.normalized_box[2], "y_max": face.normalized_box[3]}},
                "landmarks": landmarks,
                "alignment": {"success": True, "width": 160, "height": 160, "format": "image/jpeg", "crop_base64": base64.b64encode(crop_buffer.getvalue()).decode("ascii")},
            })
        return {"success": True, "face_count": len(results), "image": {"width": width, "height": height, "format": "RGB"}, "faces": results, "message": "Faces detected and aligned" if results else "No faces detected"}
    finally:
        await file.close()
