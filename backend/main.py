
from io import BytesIO
import base64
from pathlib import Path
from time import perf_counter

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from backend.services.face_detection import FaceDetectionError, detect_faces
from backend.services.identity_protection import ProtectionError, evaluate_protected_image, protect_image
from backend.services.recognition_evaluation import RecognitionEvaluationError, evaluate_arcface
from backend.services.model_readiness import get_model_status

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


@app.get("/api/models/status")
async def models_status(refresh: bool = Query(False)):
    """Report local model readiness; refresh=true retries cached load failures."""
    return await run_in_threadpool(get_model_status, refresh=refresh)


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
            faces = await run_in_threadpool(detect_faces, image)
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


@app.post("/api/face/protect")
async def protect_image_endpoint(
    file: UploadFile = File(...),
    epsilon: float = Form(8.0),
    steps: int = Form(8),
    step_size: float = Form(1.0),
):
    """Run a bounded FaceNet feature-disruption experiment and return metrics."""
    request_started = perf_counter()
    contents = await file.read(MAX_FILE_SIZE + 1)
    try:
        if not contents:
            raise HTTPException(status_code=400, detail="No image was uploaded")
        if len(contents) > MAX_FILE_SIZE:
            raise HTTPException(status_code=413, detail="Image exceeds the 10 MB limit")
        try:
            with Image.open(BytesIO(contents)) as source:
                image_format = source.format
                if image_format not in ALLOWED_FORMATS:
                    raise HTTPException(status_code=415, detail="Only JPG, PNG and WebP images are supported")
                width, height = source.size
                if width * height > MAX_IMAGE_PIXELS:
                    raise HTTPException(status_code=413, detail="Image dimensions exceed the processing limit")
                source.verify()
            with Image.open(BytesIO(contents)) as source:
                image = np.asarray(source.convert("RGB"), dtype=np.uint8)
        except HTTPException:
            raise
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid readable image")

        try:
            faces = await run_in_threadpool(detect_faces, image)
        except FaceDetectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not faces:
            raise HTTPException(status_code=422, detail="No face was detected; no protection was applied")
        try:
            result = await run_in_threadpool(
                protect_image, image, faces,
                epsilon=epsilon, steps=steps, step_size=step_size,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ProtectionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Protection inference failed: {exc}") from exc

        output = result.image
        output_format = image_format
        encoded = BytesIO()
        output_image = Image.fromarray(output)
        if image_format == "JPEG":
            output_image.save(encoded, format=image_format, quality=100, subsampling=0)
        elif image_format == "WEBP":
            output_image.save(encoded, format=image_format, lossless=True)
        else:
            output_image.save(encoded, format=image_format)
        with Image.open(BytesIO(encoded.getvalue())) as encoded_image:
            serialized_output = np.asarray(encoded_image.convert("RGB"), dtype=np.uint8)
        serialized_linf = int(np.max(np.abs(serialized_output.astype(np.int16) - image.astype(np.int16))))
        if serialized_linf > epsilon:
            # Lossy JPEG quantization can add changes beyond the requested budget.
            # Return a lossless PNG in that case so the downloadable artifact obeys it.
            output_format = "PNG"
            output = result.image
            encoded = BytesIO()
            Image.fromarray(output).save(encoded, format="PNG")
            serialized_output = output
        metrics = result.metrics
        if not np.array_equal(serialized_output, result.image):
            try:
                metrics = await run_in_threadpool(evaluate_protected_image, image, serialized_output, faces, epsilon)
            except ProtectionError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(status_code=500, detail="FaceNet output evaluation failed") from exc
        else:
            metrics = dict(metrics)
        try:
            recognition_metrics = await run_in_threadpool(evaluate_arcface, image, serialized_output, faces)
        except RecognitionEvaluationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail="Independent AuraFace evaluation failed") from exc
        metrics["arcface_cosine_similarity"] = recognition_metrics["cosine_similarity"]
        metrics["recognition_evaluation"] = recognition_metrics
        metrics["processing_time_seconds"] = round(perf_counter() - request_started, 4)
        filename_extension = "jpg" if output_format == "JPEG" else output_format.lower()
        return {
            "success": True,
            "protection_applied": True,
            "face_count": result.face_count,
            "image": {"width": width, "height": height, "format": "RGB", "source_file_format": image_format, "file_format": output_format},
            "protected_image": {
                "format": ALLOWED_FORMATS[output_format],
                "filename": f"{Path(file.filename or 'image').stem}-protected.{filename_extension}",
                "base64": base64.b64encode(encoded.getvalue()).decode("ascii"),
            },
            "models": {
                "protection_surrogate": "FaceNet InceptionResnetV1, VGGFace2, 512-dimensional embedding",
                "independent_evaluator": "AuraFace 512-dimensional ONNX model, ONNX Runtime CPUExecutionProvider",
            },
            "metrics": metrics,
            "message": "A bounded, model-specific feature-disruption experiment was applied. Results do not establish general identity protection.",
        }
    finally:
        await file.close()
