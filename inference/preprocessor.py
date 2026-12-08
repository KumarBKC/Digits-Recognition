"""Image preprocessing pipeline for inference."""

from __future__ import annotations

import os
from typing import List

import cv2
import numpy as np
import torch
from PIL import Image as PILImage

from models.cnn_model import INPUT_HEIGHT, INPUT_WIDTH


class ImagePreprocessor:
    """Deterministic preprocessing pipeline that prepares any image for the model.

    Every image entering the model must pass through an identical pipeline so
    that training distribution matches inference distribution.
    """

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)

    # Public API

    def preprocess_for_inference(self, image) -> torch.Tensor:
        """Convert any supported input to a model-ready tensor.

        Args:
            image: One of:
                * ``numpy.ndarray`` — OpenCV BGR or grayscale image
                * ``PIL.Image.Image`` — any mode
                * ``str`` or ``os.PathLike`` — file path

        Returns:
            Float32 tensor of shape ``[1, 1, 43, 17]`` on ``self.device``.
        """
        gray = self._to_gray(image)
        gray = self._normalize_background(gray)
        gray = self._crop_to_digit(gray)

        # cv2.resize expects (width, height)
        resized = cv2.resize(
            gray, (INPUT_WIDTH, INPUT_HEIGHT), interpolation=cv2.INTER_AREA
        )

        # Normalise pixel values to [-1, 1] matching training transforms
        arr = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5

        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        return tensor.to(self.device)

    # Internal helpers

    @staticmethod
    def _to_gray(image) -> np.ndarray:
        """Convert any supported input to a uint8 grayscale ndarray."""
        if isinstance(image, (str, os.PathLike)):
            with PILImage.open(image) as pil_img:
                return np.array(pil_img.convert("L"), dtype=np.uint8)

        if isinstance(image, PILImage.Image):
            return np.array(image.convert("L"), dtype=np.uint8)

        if isinstance(image, np.ndarray):
            if image.ndim == 2:
                return image.astype(np.uint8)
            if image.ndim == 3:
                if image.shape[2] == 1:
                    return image[:, :, 0].astype(np.uint8)
                if image.shape[2] == 3:
                    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                if image.shape[2] == 4:
                    return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)

        raise TypeError(f"Unsupported image type: {type(image)}")

    @staticmethod
    def _normalize_background(gray: np.ndarray) -> np.ndarray:
        """Invert image if background is dark (assume ink-on-white convention)."""
        border_pixels = np.concatenate(
            [
                gray[:5, :].ravel(),
                gray[-5:, :].ravel(),
                gray[:, :5].ravel(),
                gray[:, -5:].ravel(),
            ]
        )
        mean_border = float(border_pixels.mean()) if border_pixels.size > 0 else 128.0

        if mean_border < 128:
            return cv2.bitwise_not(gray)
        return gray

    @staticmethod
    def _crop_to_digit(gray: np.ndarray) -> np.ndarray:
        """Crop to digit bounding box, removing surrounding whitespace."""
        _, binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        coords = cv2.findNonZero(binary)

        if coords is None:
            return gray

        x, y, w, h = cv2.boundingRect(coords)
        pad = 4
        h_img, w_img = gray.shape
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w_img, x + w + pad)
        y1 = min(h_img, y + h + pad)

        cropped = gray[y0:y1, x0:x1]
        if cropped.size == 0 or cropped.shape[0] < 8 or cropped.shape[1] < 4:
            return gray
        return cropped


def segment_digits(image: PILImage.Image) -> List[PILImage.Image]:
    """Segment a multi-digit image into individual digit ROI images (left-to-right)."""
    gray_np = np.array(image.convert("L"), dtype=np.uint8)
    gray_np = ImagePreprocessor._normalize_background(gray_np)
    _, binary = cv2.threshold(
        gray_np, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= 50]
    boxes.sort(key=lambda b: b[0])

    # Merge horizontally close boxes (handles multi-stroke digits like '4', '5')
    merged_boxes: List[List[int]] = []
    for x, y, w, h in boxes:
        if not merged_boxes:
            merged_boxes.append([x, y, w, h])
            continue
        lx, ly, lw, lh = merged_boxes[-1]
        if x <= lx + lw + 12:
            nx = min(x, lx)
            ny = min(y, ly)
            nw = max(x + w, lx + lw) - nx
            nh = max(y + h, ly + lh) - ny
            merged_boxes[-1] = [nx, ny, nw, nh]
        else:
            merged_boxes.append([x, y, w, h])

    h_img, w_img = gray_np.shape
    pad = 8
    rois: List[PILImage.Image] = []
    for x, y, w, h in merged_boxes:
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w_img, x + w + pad), min(h_img, y + h + pad)
        rois.append(PILImage.fromarray(gray_np[y0:y1, x0:x1]))

    return rois
