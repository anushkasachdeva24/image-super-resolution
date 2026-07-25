"""
Utility functions for image validation, preprocessing, postprocessing,
and quality metric calculation (PSNR / SSIM).
"""

import io
import numpy as np
import cv2
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# Image formats accepted by the API
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}
MAX_FILE_SIZE_MB = 10


def validate_image(content_type: str, file_size: int) -> None:
    """
    Validates the uploaded file's type and size.
    Raises ValueError with a descriptive message if invalid.
    """
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise ValueError(
            f"Unsupported file type '{content_type}'. "
            f"Please upload a JPEG or PNG image."
        )

    max_size_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
    if file_size > max_size_bytes:
        raise ValueError(
            f"File too large. Maximum allowed size is {MAX_FILE_SIZE_MB} MB."
        )


def bytes_to_image(image_bytes: bytes) -> np.ndarray:
    """Converts raw uploaded bytes into an RGB numpy array (H, W, 3)."""
    try:
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise ValueError("Could not read the uploaded file as an image.") from exc

    return np.array(pil_image)


def resize_image(image: np.ndarray, max_dimension: int = 512) -> np.ndarray:
    """
    Resizes large images down to a manageable max dimension so that
    inference stays fast, while keeping the aspect ratio.
    """
    height, width = image.shape[:2]
    largest_side = max(height, width)

    if largest_side <= max_dimension:
        return image

    scale = max_dimension / largest_side
    new_width = int(width * scale)
    new_height = int(height * scale)

    return cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)


def simulate_low_resolution(image: np.ndarray, downscale_factor: int = 3) -> np.ndarray:
    """
    Simulates a low-resolution input the way the original SRCNN paper does:
    1. Downscale the image (loses detail).
    2. Upscale it back to the original size using bicubic interpolation.

    The result is a blurry image of the SAME dimensions as the original,
    which is what SRCNN expects as input (it refines, rather than resizes).
    """
    height, width = image.shape[:2]

    small_width = max(1, width // downscale_factor)
    small_height = max(1, height // downscale_factor)

    downscaled = cv2.resize(
        image, (small_width, small_height), interpolation=cv2.INTER_CUBIC
    )
    upscaled = cv2.resize(
        downscaled, (width, height), interpolation=cv2.INTER_CUBIC
    )

    return upscaled


def image_to_tensor_array(image: np.ndarray) -> np.ndarray:
    """Normalizes an RGB uint8 image (H, W, 3) to a float32 array in [0, 1]."""
    return image.astype(np.float32) / 255.0


def tensor_array_to_image(array: np.ndarray) -> np.ndarray:
    """Converts a float32 array in [0, 1] back to an RGB uint8 image."""
    array = np.clip(array, 0.0, 1.0)
    return (array * 255.0).round().astype(np.uint8)


def calculate_psnr(original: np.ndarray, enhanced: np.ndarray) -> float:
    """Computes Peak Signal-to-Noise Ratio between two images (higher is better)."""
    return float(peak_signal_noise_ratio(original, enhanced, data_range=255))


def calculate_ssim(original: np.ndarray, enhanced: np.ndarray) -> float:
    """Computes Structural Similarity Index between two images (closer to 1 is better)."""
    return float(
        structural_similarity(original, enhanced, channel_axis=2, data_range=255)
    )


def image_to_bytes(image: np.ndarray, image_format: str = "PNG") -> bytes:
    """Converts an RGB numpy array back into encoded image bytes for the response."""
    pil_image = Image.fromarray(image)
    buffer = io.BytesIO()
    pil_image.save(buffer, format=image_format)
    return buffer.getvalue()
