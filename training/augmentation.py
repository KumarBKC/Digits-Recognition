"""Augmentation transforms for training the digit recognition model.

Includes:
  - Geometric: rotation, affine, perspective, elastic deformation
  - Morphological: random erosion/dilation (pen thickness variation)
  - Pixel-level: color jitter, Gaussian blur, brightness inversion, noise
  - Regularization: Random Erasing (Cutout)
"""

import random

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from models.cnn_model import INPUT_HEIGHT, INPUT_WIDTH


class AddGaussianNoise:
    """Add Gaussian noise to a tensor with a given probability."""

    def __init__(self, mean: float = 0.0, std: float = 0.05, p: float = 0.4):
        self.mean = mean
        self.std = std
        self.p = p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() < self.p:
            noise = torch.randn_like(tensor) * self.std + self.mean
            augmented = tensor + noise
            return augmented.clamp(-1.0, 1.0)
        return tensor

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(mean={self.mean}, std={self.std}, p={self.p})"
        )


class InvertBrightness:
    """Randomly invert image brightness (white-on-black ↔ black-on-white)."""

    def __init__(self, p: float = 0.3):
        self.p = p

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if random.random() < self.p:
            return 1.0 - tensor  # assumes tensor in [0, 1] before Normalize
        return tensor

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(p={self.p})"


class RandomMorphology:
    """Randomly erode or dilate to simulate pen thickness variation.

    Works on PIL Images. Place before ToTensor() in the pipeline.
    Erosion thins strokes; dilation thickens them — this is critical
    for robustness to different writing instruments and pressures.
    """

    def __init__(self, kernel_size: int = 2, p: float = 0.3):
        self.kernel_size = kernel_size
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img

        arr = np.array(img)
        kernel = np.ones((self.kernel_size, self.kernel_size), np.uint8)
        if random.random() < 0.5:
            arr = cv2.erode(arr, kernel, iterations=1)
        else:
            arr = cv2.dilate(arr, kernel, iterations=1)
        return Image.fromarray(arr)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(kernel_size={self.kernel_size}, p={self.p})"


# Training transforms — applied only to the train split
train_transforms = transforms.Compose(
    [
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((INPUT_HEIGHT, INPUT_WIDTH)),
        # Geometric augmentations
        transforms.RandomRotation(degrees=12, fill=255),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.1, 0.1),
            shear=5,
            fill=255,
        ),
        transforms.RandomPerspective(
            distortion_scale=0.2,
            p=0.3,
            fill=255,
        ),
        # Elastic deformation — simulates natural handwriting variation
        transforms.ElasticTransform(alpha=8.0, sigma=3.0),
        # Morphological augmentation — simulates pen thickness variation
        RandomMorphology(kernel_size=2, p=0.3),
        # Pixel-level augmentations
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))],
            p=0.3,
        ),
        transforms.ToTensor(),  # → [0, 1] float32
        InvertBrightness(p=0.3),
        transforms.Normalize(mean=[0.5], std=[0.5]),  # → [-1, 1]
        # Noise augmentation (applied post-tensor)
        AddGaussianNoise(mean=0.0, std=0.05, p=0.4),
        # Random erasing — forces recognition from partial information
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.15), ratio=(0.3, 3.0)),
    ]
)

# Validation / Test transforms — deterministic, no randomness
val_transforms = transforms.Compose(
    [
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((INPUT_HEIGHT, INPUT_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ]
)


if __name__ == "__main__":
    import argparse
    import os
    import random as rnd
    import sys

    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--data_root", type=str, default="./data/dataset/train")
    args = parser.parse_args()

    if args.preview:
        # Collect all image paths
        image_paths = []
        for root, _, files in os.walk(args.data_root):
            for f in files:
                if f.lower().endswith(".png"):
                    image_paths.append(os.path.join(root, f))

        if not image_paths:
            print("No images found in", args.data_root)
            sys.exit(1)

        sample_path = rnd.choice(image_paths)
        img = Image.open(sample_path).convert("L")

        fig, axes = plt.subplots(1, args.n + 1, figsize=(3 * (args.n + 1), 4))
        axes[0].imshow(img, cmap="gray")
        axes[0].set_title("Original")
        axes[0].axis("off")

        for i in range(1, args.n + 1):
            aug_tensor = train_transforms(img)
            aug_img = aug_tensor.squeeze().numpy()
            axes[i].imshow(aug_img, cmap="gray")
            axes[i].set_title(f"Aug {i}")
            axes[i].axis("off")

        plt.suptitle(f"Augmentation preview: {os.path.basename(sample_path)}")
        plt.tight_layout()
        plt.savefig("augmentation_preview.png", dpi=100)
        print("Saved augmentation_preview.png")
        plt.show()
