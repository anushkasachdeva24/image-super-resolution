"""
Centralized configuration for the SRCNN training pipeline.

Every path is resolved relative to this file (backend/), so training
works the same way regardless of which directory you run `python train.py`
from. Override any of these from the command line — see `train.py --help`.
"""

import os
import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# BACKEND_DIR = .../image-super-resolution/backend
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset root, expected layout:
#   backend/dataset/DIV2K_train_HR_small/*.png
#   backend/dataset/DIV2K_valid_HR/*.png
DATASET_DIR = os.path.join(BACKEND_DIR, "dataset")
TRAIN_HR_DIR = os.path.join(DATASET_DIR, "DIV2K_train_HR_small")
VALID_HR_DIR = os.path.join(DATASET_DIR, "DIV2K_valid_HR")

# Where the FastAPI app (app/inference.py) looks for the trained model.
# DO NOT change this path without also updating app/inference.py.
MODELS_DIR = os.path.join(BACKEND_DIR, "models")
FINAL_MODEL_PATH = os.path.join(MODELS_DIR, "srcnn.pth")

# Checkpoints (full training state: model + optimizer + scheduler + epoch)
# are kept separate from the deployable weights file above.
CHECKPOINT_DIR = os.path.join(BACKEND_DIR, "checkpoints")
LATEST_CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "latest.pth")

# ---------------------------------------------------------------------------
# Data / preprocessing
# ---------------------------------------------------------------------------
# Must match app/utils.simulate_low_resolution()'s default so that the
# LR-generation process the model is trained on matches exactly what it
# will see at inference time.
DOWNSCALE_FACTOR = 3

# SRCNN is trained on small square patches cropped from HR images rather
# than full 2K DIV2K images (memory + lets the model see many more varied
# samples per epoch). Patch size must be divisible by DOWNSCALE_FACTOR so
# the down/up-sample round-trip lands back on an exact pixel grid.
PATCH_SIZE = 96  # HR patch size (LR input is upscaled back to this size)

# Number of random patches to sample from each HR image, per epoch.
PATCHES_PER_IMAGE = 8

# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE = 16
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4
NUM_WORKERS = 4  # DataLoader worker processes; set to 0 on Windows if issues arise

# ReduceLROnPlateau: halve the LR if validation loss stalls for 5 epochs
LR_SCHEDULER_FACTOR = 0.5
LR_SCHEDULER_PATIENCE = 5
LR_MIN = 1e-7

# Save a checkpoint (for resuming) every N epochs, in addition to always
# saving the single best model and the latest checkpoint.
CHECKPOINT_EVERY = 5

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")