"""
Training pipeline for the existing SRCNN model (backend/app/model.py).

Run from the `backend/` directory:

    python train.py
    python train.py --epochs 30 --batch-size 32
    python train.py --resume                # resume from last checkpoint

On completion, the best-performing weights (lowest validation loss) are
saved to `backend/models/srcnn.pth` -- the exact path `app/inference.py`
already checks for. No changes to the FastAPI inference code are needed;
just restart the backend afterwards and it will pick the weights up.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

import config
from dataset import SRCNNTrainDataset, SRCNNValidationDataset

# Make sure `app` (backend/app) is importable regardless of the working
# directory this script is launched from.
sys.path.insert(0, config.BACKEND_DIR)
from app.model import SRCNN  # noqa: E402  (reusing the existing architecture, unmodified)


# ---------------------------------------------------------------------------
# Dataset presence check
# ---------------------------------------------------------------------------
def verify_dataset_present() -> None:
    """
    Fails fast with clear download instructions if DIV2K isn't in place,
    instead of letting the DataLoader crash deep in a worker process.
    """
    missing = [
        d for d in (config.TRAIN_HR_DIR, config.VALID_HR_DIR) if not os.path.isdir(d)
    ]
    if missing:
        print("=" * 78)
        print("DIV2K dataset not found.")
        print("Expected folder layout:")
        print(f"  {config.TRAIN_HR_DIR}")
        print(f"  {config.VALID_HR_DIR}")
        print()
        print("Download instructions:")
        print("  1. Training HR images (~3.3 GB):")
        print("     https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip")
        print("  2. Validation HR images (~440 MB):")
        print("     https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip")
        print()
        print("  Unzip both so you end up with:")
        print(f"     {config.DATASET_DIR}{os.sep}DIV2K_train_HR{os.sep}*.png")
        print(f"     {config.DATASET_DIR}{os.sep}DIV2K_valid_HR{os.sep}*.png")
        print()
        print("  (PowerShell example, run from backend/)")
        print("     mkdir dataset")
        print("     cd dataset")
        print("     curl.exe -o DIV2K_train_HR.zip https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip")
        print("     curl.exe -o DIV2K_valid_HR.zip https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip")
        print("     tar -xf DIV2K_train_HR.zip")
        print("     tar -xf DIV2K_valid_HR.zip")
        print("=" * 78)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def batch_psnr_ssim(pred: torch.Tensor, target: torch.Tensor) -> tuple:
    """
    Computes mean PSNR/SSIM over a batch. Tensors are (N, 3, H, W) floats
    in [0, 1]; converted to uint8 RGB to match app/utils.py's metric
    functions exactly (data_range=255), so numbers reported during
    training are directly comparable to what the API reports at inference.
    """
    pred_np = pred.clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    target_np = target.clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()

    psnr_values, ssim_values = [], []
    for p, t in zip(pred_np, target_np):
        psnr_values.append(peak_signal_noise_ratio(t, p, data_range=255))
        ssim_values.append(structural_similarity(t, p, channel_axis=2, data_range=255))
    return float(np.mean(psnr_values)), float(np.mean(ssim_values))


# ---------------------------------------------------------------------------
# Train / validate for one epoch
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device, epoch, total_epochs) -> float:
    model.train()
    running_loss = 0.0
    progress = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [train]", leave=False)

    for lr_batch, hr_batch in progress:
        lr_batch, hr_batch = lr_batch.to(device, non_blocking=True), hr_batch.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        output = model(lr_batch)
        loss = criterion(output, hr_batch)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * lr_batch.size(0)
        progress.set_postfix(loss=f"{loss.item():.6f}")

    return running_loss / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, criterion, device, epoch, total_epochs) -> tuple:
    model.eval()
    running_loss = 0.0
    psnr_total, ssim_total, n_batches = 0.0, 0.0, 0
    progress = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [val]  ", leave=False)

    for lr_batch, hr_batch in progress:
        lr_batch, hr_batch = lr_batch.to(device, non_blocking=True), hr_batch.to(device, non_blocking=True)

        output = model(lr_batch)
        loss = criterion(output, hr_batch)
        running_loss += loss.item() * lr_batch.size(0)

        batch_psnr, batch_ssim = batch_psnr_ssim(output, hr_batch)
        psnr_total += batch_psnr
        ssim_total += batch_ssim
        n_batches += 1
        progress.set_postfix(loss=f"{loss.item():.6f}", psnr=f"{batch_psnr:.2f}")

    val_loss = running_loss / len(loader.dataset)
    avg_psnr = psnr_total / n_batches
    avg_ssim = ssim_total / n_batches
    return val_loss, avg_psnr, avg_ssim


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
def save_checkpoint(path, model, optimizer, scheduler, epoch, best_val_loss):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
        },
        path,
    )


def load_checkpoint(path, model, optimizer, scheduler, device):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    start_epoch = checkpoint["epoch"] + 1
    best_val_loss = checkpoint["best_val_loss"]
    print(f"Resumed from checkpoint '{path}' -> starting at epoch {start_epoch}")
    return start_epoch, best_val_loss


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Train the SRCNN model.")
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--patch-size", type=int, default=config.PATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument(
        "--resume",
        action="store_true",
        help=f"Resume from {config.LATEST_CHECKPOINT_PATH} if it exists.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    verify_dataset_present()

    device = config.DEVICE
    print(f"Using device: {device}")
    if device.type == "cpu":
        print("WARNING: CUDA not available, training on CPU will be slow.")

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    # --- Data -----------------------------------------------------------
    train_dataset = SRCNNTrainDataset(config.TRAIN_HR_DIR, patch_size=args.patch_size)
    val_dataset = SRCNNValidationDataset(config.VALID_HR_DIR)

    print(f"Train images: {len(train_dataset.image_paths)} "
          f"({len(train_dataset)} patches/epoch)")
    print(f"Validation images: {len(val_dataset.image_paths)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # --- Model / optimizer / loss / scheduler ---------------------------
    model = SRCNN(num_channels=3).to(device)  # reusing app/model.py, unmodified
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=args.lr)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config.LR_SCHEDULER_FACTOR,
        patience=config.LR_SCHEDULER_PATIENCE,
        min_lr=config.LR_MIN,
    )

    start_epoch = 1
    best_val_loss = float("inf")

    if args.resume and os.path.exists(config.LATEST_CHECKPOINT_PATH):
        start_epoch, best_val_loss = load_checkpoint(
            config.LATEST_CHECKPOINT_PATH, model, optimizer, scheduler, device
        )
    elif args.resume:
        print(f"--resume passed but no checkpoint found at {config.LATEST_CHECKPOINT_PATH}; starting fresh.")

    # --- Training loop ----------------------------------------------------
    for epoch in range(start_epoch, args.epochs + 1):
        start_time = time.time()

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, args.epochs
        )
        val_loss, val_psnr, val_ssim = validate(
            model, val_loader, criterion, device, epoch, args.epochs
        )
        scheduler.step(val_loss)

        elapsed = time.time() - start_time
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"train_loss: {train_loss:.6f} | val_loss: {val_loss:.6f} | "
            f"val_PSNR: {val_psnr:.2f} dB | val_SSIM: {val_ssim:.4f} | "
            f"lr: {current_lr:.2e} | {elapsed:.1f}s"
        )

        # Always keep a "latest" checkpoint so training can be resumed.
        save_checkpoint(config.LATEST_CHECKPOINT_PATH, model, optimizer, scheduler, epoch, best_val_loss)

        # Periodic numbered checkpoint.
        if epoch % config.CHECKPOINT_EVERY == 0:
            periodic_path = os.path.join(config.CHECKPOINT_DIR, f"checkpoint_epoch_{epoch}.pth")
            save_checkpoint(periodic_path, model, optimizer, scheduler, epoch, best_val_loss)
            print(f"  Saved periodic checkpoint: {periodic_path}")

        # Best model (by validation loss) -> deployable weights file.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), config.FINAL_MODEL_PATH)
            print(f"  New best model (val_loss={val_loss:.6f}) -> saved to {config.FINAL_MODEL_PATH}")

    print("\nTraining complete.")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Best weights saved at: {config.FINAL_MODEL_PATH}")
    print("Restart the FastAPI backend to load the trained weights "
          "(app/inference.py picks this file up automatically).")


if __name__ == "__main__":
    main()