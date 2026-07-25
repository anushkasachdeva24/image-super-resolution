"""
Inference pipeline: ties together preprocessing, the SRCNN model,
and postprocessing into a single easy-to-call function.
"""

import os
import time
import torch
import numpy as np

from app.model import SRCNN
from app.utils import (
    resize_image,
    simulate_low_resolution,
    image_to_tensor_array,
    tensor_array_to_image,
    calculate_psnr,
    calculate_ssim,
)

MODEL_WEIGHTS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "models", "srcnn.pth"
)

# Run on GPU if available, otherwise fall back to CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SuperResolutionService:
    """Loads the SRCNN model once and exposes a method to enhance images."""

    def __init__(self):
        self.model = SRCNN(num_channels=3).to(DEVICE)
        self._load_weights()
        self.model.eval()

    def _load_weights(self) -> None:
        """
        Loads trained weights if a checkpoint is available.
        Otherwise, the model runs with its randomly initialized weights
        (useful for demoing the pipeline before training is complete).
        """
        if os.path.exists(MODEL_WEIGHTS_PATH):
            state_dict = torch.load(MODEL_WEIGHTS_PATH, map_location=DEVICE)
            self.model.load_state_dict(state_dict)
            print(f"Loaded SRCNN weights from {MODEL_WEIGHTS_PATH}")
        else:
            print(
                "No trained weights found at "
                f"{MODEL_WEIGHTS_PATH}. Running with randomly initialized weights. "
                "See README for training instructions."
            )

    @torch.no_grad()
    def enhance(self, original_image: np.ndarray) -> dict:
        """
        Runs the full super-resolution pipeline on an uploaded image.

        Returns a dictionary containing the enhanced image plus
        evaluation metrics (PSNR, SSIM) and processing time.
        """
        start_time = time.time()

        # Keep inference fast and memory-safe on large uploads
        original_image = resize_image(original_image, max_dimension=512)

        # Simulate a low-resolution input (bicubic down + up-sample)
        low_res_image = simulate_low_resolution(original_image, downscale_factor=3)

        # Convert to a normalized tensor: (1, 3, H, W)
        input_array = image_to_tensor_array(low_res_image)
        input_tensor = (
            torch.from_numpy(input_array).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
        )

        # Run the SRCNN forward pass
        output_tensor = self.model(input_tensor)

        # Convert back to an RGB uint8 image
        output_array = output_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
        enhanced_image = tensor_array_to_image(output_array)

        processing_time = round(time.time() - start_time, 4)

        # Metrics compare the enhanced output against the original upload
        # (treated as ground truth), which is the standard SRCNN evaluation setup
        psnr_score = calculate_psnr(original_image, enhanced_image)
        ssim_score = calculate_ssim(original_image, enhanced_image)

        return {
            "original_image": original_image,
            "enhanced_image": enhanced_image,
            "psnr": round(psnr_score, 2),
            "ssim": round(ssim_score, 4),
            "processing_time_seconds": processing_time,
        }


# A single shared instance, loaded once when the FastAPI app starts
super_resolution_service = SuperResolutionService()
