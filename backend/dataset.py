"""
DIV2K dataset loader for SRCNN training.

Generates paired (low-resolution, high-resolution) patches on the fly:
  1. A patch is cropped from a DIV2K high-resolution image.
  2. That patch is bicubic-downscaled, then bicubic-upscaled back to the
     same size -- this is IDENTICAL to `simulate_low_resolution()` in
     `app/utils.py`, so the model is trained on exactly the kind of input
     it will receive from the live FastAPI inference pipeline.

SRCNN therefore learns to map a blurry, same-size input -> a sharp output,
rather than learning to upscale spatial dimensions (no PixelShuffle /
deconv layers, matching the 3-layer architecture in app/model.py).
"""

import glob
import os
import random
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

import config

VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


def list_images(directory: str) -> List[str]:
    """Returns a sorted list of image file paths in a directory."""
    paths = []
    for ext in VALID_EXTENSIONS:
        paths.extend(glob.glob(os.path.join(directory, f"*{ext}")))
        paths.extend(glob.glob(os.path.join(directory, f"*{ext.upper()}")))
    return sorted(set(paths))


def generate_lr(hr_patch: np.ndarray, downscale_factor: int = config.DOWNSCALE_FACTOR) -> np.ndarray:
    """
    Recreates a low-resolution version of `hr_patch`, same-size, blurred.
    Mirrors `simulate_low_resolution()` in app/utils.py exactly, so the
    train-time degradation matches the inference-time degradation.
    """
    height, width = hr_patch.shape[:2]
    small_w = max(1, width // downscale_factor)
    small_h = max(1, height // downscale_factor)

    downscaled = cv2.resize(hr_patch, (small_w, small_h), interpolation=cv2.INTER_CUBIC)
    upscaled = cv2.resize(downscaled, (width, height), interpolation=cv2.INTER_CUBIC)
    return upscaled


def to_tensor(image_uint8: np.ndarray) -> torch.Tensor:
    """(H, W, 3) uint8 RGB -> (3, H, W) float32 tensor in [0, 1]."""
    array = image_uint8.astype(np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _read_rgb(path: str) -> np.ndarray:
    """Reads an image file as an RGB numpy array (H, W, 3), uint8."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class SRCNNTrainDataset(Dataset):
    """
    Random-crop training dataset. Every epoch samples `patches_per_image`
    random patches from each HR image, with random flip/rotation
    augmentation, so the effective number of unique training samples per
    epoch is large even though DIV2K only has ~800 training images.
    """

    def __init__(
        self,
        hr_dir: str,
        patch_size: int = config.PATCH_SIZE,
        patches_per_image: int = config.PATCHES_PER_IMAGE,
        downscale_factor: int = config.DOWNSCALE_FACTOR,
    ):
        self.image_paths = list_images(hr_dir)
        if not self.image_paths:
            raise FileNotFoundError(
                f"No training images found in '{hr_dir}'. "
                "See README / the dataset download instructions before training."
            )
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image
        self.downscale_factor = downscale_factor

    def __len__(self) -> int:
        return len(self.image_paths) * self.patches_per_image

    def _random_crop(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        ps = self.patch_size

        # If the source image is smaller than the patch size (rare in
        # DIV2K, but guards against corrupt/small files), upscale it first.
        if h < ps or w < ps:
            scale = ps / min(h, w)
            image = cv2.resize(image, (max(ps, int(w * scale)), max(ps, int(h * scale))))
            h, w = image.shape[:2]

        top = random.randint(0, h - ps)
        left = random.randint(0, w - ps)
        return image[top : top + ps, left : left + ps]

    @staticmethod
    def _augment(patch: np.ndarray) -> np.ndarray:
        """Random horizontal flip + 90-degree rotation for data augmentation."""
        if random.random() < 0.5:
            patch = np.fliplr(patch)
        if random.random() < 0.5:
            patch = np.flipud(patch)
        k = random.randint(0, 3)
        if k:
            patch = np.rot90(patch, k)
        return np.ascontiguousarray(patch)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image_idx = idx // self.patches_per_image
        hr_image = _read_rgb(self.image_paths[image_idx])

        hr_patch = self._random_crop(hr_image)
        hr_patch = self._augment(hr_patch)
        lr_patch = generate_lr(hr_patch, self.downscale_factor)

        return to_tensor(lr_patch), to_tensor(hr_patch)


class SRCNNValidationDataset(Dataset):
    """
    Deterministic validation dataset: one center-cropped patch per image,
    no augmentation, so validation loss / PSNR / SSIM are stable and
    comparable across epochs.
    """

    def __init__(
        self,
        hr_dir: str,
        patch_size: int = 256,
        downscale_factor: int = config.DOWNSCALE_FACTOR,
    ):
        self.image_paths = list_images(hr_dir)
        if not self.image_paths:
            raise FileNotFoundError(
                f"No validation images found in '{hr_dir}'. "
                "See README / the dataset download instructions before training."
            )
        self.patch_size = patch_size
        self.downscale_factor = downscale_factor

    def __len__(self) -> int:
        return len(self.image_paths)

    def _center_crop(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        ps = self.patch_size

        if h < ps or w < ps:
            scale = ps / min(h, w)
            image = cv2.resize(image, (max(ps, int(w * scale)), max(ps, int(h * scale))))
            h, w = image.shape[:2]

        top = (h - ps) // 2
        left = (w - ps) // 2
        return image[top : top + ps, left : left + ps]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        hr_image = _read_rgb(self.image_paths[idx])
        hr_patch = self._center_crop(hr_image)
        lr_patch = generate_lr(hr_patch, self.downscale_factor)
        return to_tensor(lr_patch), to_tensor(hr_patch)