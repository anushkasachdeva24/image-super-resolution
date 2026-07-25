"""
FastAPI application entry point.

Exposes a single /enhance endpoint that accepts an uploaded image,
runs it through the SRCNN super-resolution pipeline, and returns
the enhanced image (base64-encoded) along with quality metrics.
"""

import base64
import logging

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.utils import validate_image, bytes_to_image, image_to_bytes
from app.inference import super_resolution_service

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("srcnn-api")

app = FastAPI(
    title="Image Super Resolution API",
    description="A FastAPI backend that enhances image quality using an SRCNN model.",
    version="1.0.0",
)

# Allow the React (Vite) frontend running on localhost to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class EnhanceResponse(BaseModel):
    original_image: str  # base64-encoded PNG
    enhanced_image: str  # base64-encoded PNG
    psnr: float
    ssim: float
    processing_time_seconds: float


@app.get("/")
def read_root():
    """Simple health check endpoint."""
    return {"status": "ok", "message": "Image Super Resolution API is running."}


@app.post("/enhance", response_model=EnhanceResponse)
async def enhance_image(file: UploadFile = File(...)):
    """
    Accepts an uploaded image, runs SRCNN super-resolution on it,
    and returns the enhanced image along with PSNR, SSIM, and
    processing time.
    """
    try:
        file_bytes = await file.read()
        validate_image(content_type=file.content_type, file_size=len(file_bytes))
    except ValueError as validation_error:
        raise HTTPException(status_code=400, detail=str(validation_error))

    try:
        original_np_image = bytes_to_image(file_bytes)
    except ValueError as read_error:
        raise HTTPException(status_code=400, detail=str(read_error))

    try:
        result = super_resolution_service.enhance(original_np_image)
    except Exception as inference_error:
        logger.exception("Inference failed")
        raise HTTPException(
            status_code=500,
            detail="Something went wrong while enhancing the image. Please try again.",
        ) from inference_error

    original_b64 = base64.b64encode(image_to_bytes(result["original_image"])).decode("utf-8")
    enhanced_b64 = base64.b64encode(image_to_bytes(result["enhanced_image"])).decode("utf-8")

    return EnhanceResponse(
        original_image=original_b64,
        enhanced_image=enhanced_b64,
        psnr=result["psnr"],
        ssim=result["ssim"],
        processing_time_seconds=result["processing_time_seconds"],
    )
