"""Single and batch image prediction pipeline."""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch

from inference.preprocessor import ImagePreprocessor
from models.cnn_model import DigitCNN


@dataclass
class PredictionResult:
    """Result returned by :class:`DigitPredictor`."""

    digit: int
    confidence: float
    all_probs: List[float]
    processing_time_ms: float

    def top_k(self, k: int = 3) -> List[Tuple[int, float]]:
        """Return the top-k ``(digit, probability)`` pairs, highest first."""
        indexed = sorted(enumerate(self.all_probs), key=lambda x: x[1], reverse=True)
        return indexed[:k]

    @property
    def entropy(self) -> float:
        """Shannon entropy of the probability distribution (in nats)."""
        return -sum(p * math.log(p + 1e-12) for p in self.all_probs)


class DigitPredictor:
    """Load a trained DigitCNN checkpoint and run predictions."""

    DEFAULT_CONFIDENCE_THRESHOLD: float = 0.65

    def __init__(self, model_path: str, device: str = "auto"):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Checkpoint not found: '{model_path}'. "
                "Train a model first with train.py or provide a valid path."
            )

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model_path = model_path

        self.model = DigitCNN()
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.preprocessor = ImagePreprocessor(device=str(self.device))

    def predict(self, image) -> PredictionResult:
        """Run inference on a single image."""
        t0 = time.perf_counter()
        tensor = self.preprocessor.preprocess_for_inference(image)

        with torch.no_grad():
            probs = self.model.predict_proba(tensor)

        probs_list = probs.squeeze(0).cpu().tolist()
        digit = int(torch.argmax(probs).item())
        return PredictionResult(
            digit=digit,
            confidence=float(probs_list[digit]),
            all_probs=probs_list,
            processing_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def predict_batch(self, images: list) -> List[PredictionResult]:
        """Run batched inference on a list of images."""
        if not images:
            return []

        t0 = time.perf_counter()
        tensors = [self.preprocessor.preprocess_for_inference(img) for img in images]
        batch = torch.cat(tensors, dim=0)

        with torch.no_grad():
            probs = self.model.predict_proba(batch)

        per_image_ms = ((time.perf_counter() - t0) * 1000.0) / len(images)
        results: List[PredictionResult] = []
        for i in range(len(images)):
            probs_list = probs[i].cpu().tolist()
            digit = int(probs[i].argmax().item())
            results.append(
                PredictionResult(
                    digit=digit,
                    confidence=float(probs_list[digit]),
                    all_probs=probs_list,
                    processing_time_ms=per_image_ms,
                )
            )
        return results

    @classmethod
    def is_confident(
        cls, result: PredictionResult, threshold: Optional[float] = None
    ) -> bool:
        """Return True if the prediction confidence meets the threshold."""
        cutoff = cls.DEFAULT_CONFIDENCE_THRESHOLD if threshold is None else threshold
        return result.confidence >= cutoff

    @staticmethod
    def is_uncertain(
        result: PredictionResult,
        margin_threshold: float = 0.2,
        entropy_threshold: float = 1.0,
    ) -> bool:
        """Return True when top-2 margin is small or Shannon entropy is high."""
        top2 = result.top_k(2)
        margin = top2[0][1] - top2[1][1] if len(top2) >= 2 else top2[0][1]
        return margin < margin_threshold or result.entropy > entropy_threshold
