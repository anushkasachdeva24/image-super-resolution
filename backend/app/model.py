"""
SRCNN (Super-Resolution Convolutional Neural Network)

Reference: "Image Super-Resolution Using Deep Convolutional Networks"
           Dong et al., 2015

Architecture (as per the original paper):
    1. Patch extraction and representation  -> 9x9 conv, 64 filters
    2. Non-linear mapping                    -> 1x1 conv, 32 filters
    3. Reconstruction                        -> 5x5 conv, 3 filters (RGB)

SRCNN takes a low-resolution image that has already been upscaled
(via bicubic interpolation) to the target size, and learns to map it
to a sharper, high-resolution version.
"""

import torch
import torch.nn as nn


class SRCNN(nn.Module):
    """A simple 3-layer convolutional network for image super-resolution."""

    def __init__(self, num_channels: int = 3):
        super(SRCNN, self).__init__()

        # Layer 1: Feature extraction from the low-resolution input
        self.conv1 = nn.Conv2d(
            in_channels=num_channels, out_channels=64, kernel_size=9, padding=4
        )

        # Layer 2: Non-linear mapping of low-res patches to high-res patches
        self.conv2 = nn.Conv2d(
            in_channels=64, out_channels=32, kernel_size=1, padding=0
        )

        # Layer 3: Reconstruction of the final high-resolution image
        self.conv3 = nn.Conv2d(
            in_channels=32, out_channels=num_channels, kernel_size=5, padding=2
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.conv3(x)
        return x
