"""Single-image prediction pipeline."""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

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
        """Return the *k* highest-confidence (digit, probability) pairs.

        Args:
            k: Number of top predictions to return (default 3).

        Returns:
            Sorted list of ``(digit, probability)`` tuples, highest first.
        """
        indexed = list(enumerate(self.all_probs))
        indexed.sort(key=lambda x: x[1], reverse=True)
        return [(digit, prob) for digit, prob in indexed[:k]]

    @property
    def entropy(self) -> float:
        """Shannon entropy of the probability distribution (in nats).

        Lower entropy indicates more confident predictions.
        Max entropy for 10 classes is ln(10) ≈ 2.303.
        """
        return -sum(
            p * math.log(p + 1e-12) for p in self.all_probs
        )

    def __repr__(self) -> str:
        return (
            f"PredictionResult(digit={self.digit}, "
            f"confidence={self.confidence:.4f}, "
            f"time={self.processing_time_ms:.1f}ms)"
        )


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

        self._checkpoint_epoch = checkpoint.get("epoch", None)
        self._checkpoint_acc = checkpoint.get("val_acc", None)
        self._checkpoint_loss = checkpoint.get("val_loss", None)

        self.preprocessor = ImagePreprocessor(device=str(self.device))

    @property
    def checkpoint_info(self) -> Dict[str, Optional[float]]:
        """Return metadata about the loaded checkpoint.

        Returns:
            Dict with ``epoch``, ``val_acc``, ``val_loss``, and ``model_path``.
        """
        return {
            "model_path": self.model_path,
            "epoch": self._checkpoint_epoch,
            "val_acc": self._checkpoint_acc,
            "val_loss": self._checkpoint_loss,
        }

    def preprocess(self, image) -> torch.Tensor:
        """Preprocess any supported input to a model-ready tensor."""
        return self.preprocessor.preprocess_for_inference(image)

    def predict(self, image) -> PredictionResult:
        """Run inference on a single image.

        Args:
            image: ``np.ndarray`` (BGR), ``PIL.Image``, or file path.

        Returns:
            :class:`PredictionResult` with digit, confidence and probabilities.
        """
        t0 = time.perf_counter()

        tensor = self.preprocess(image)  # [1, 1, 43, 17]

        with torch.no_grad():
            probs = self.model.predict_proba(tensor)  # [1, 10]

        probs_list = probs.squeeze(0).cpu().tolist()
        digit = int(torch.argmax(probs).item())
        confidence = float(probs_list[digit])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        result = PredictionResult(
            digit=digit,
            confidence=confidence,
            all_probs=probs_list,
            processing_time_ms=elapsed_ms,
        )
        return result

    def predict_batch(self, images: list) -> List[PredictionResult]:
        """Run inference on a list of images efficiently.

        Images are stacked into a single batch tensor for GPU efficiency.

        Args:
            images: List of inputs accepted by :meth:`preprocess`.

        Returns:
            List of :class:`PredictionResult`, one per image.
        """
        if not images:
            return []

        t0 = time.perf_counter()

        tensors = [self.preprocess(img) for img in images]  # list of [1,1,43,17]
        batch = torch.cat(tensors, dim=0)  # [N, 1, 43, 17]

        with torch.no_grad():
            probs = self.model.predict_proba(batch)  # [N, 10]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_image_ms = elapsed_ms / len(images)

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
        """Return True if the prediction is ambiguous.

        A prediction is considered uncertain when the confidence margin
        between the top two classes is below ``margin_threshold`` **or**
        the entropy exceeds ``entropy_threshold``.

        This is useful for flagging predictions that may need human review.

        Args:
            result: The prediction result to evaluate.
            margin_threshold: Minimum gap between top-1 and top-2
                probabilities (default 0.2).
            entropy_threshold: Maximum acceptable Shannon entropy
                (default 1.0 nats).
        """
        top2 = result.top_k(2)
        margin = top2[0][1] - top2[1][1] if len(top2) >= 2 else top2[0][1]
        return margin < margin_threshold or result.entropy > entropy_threshold
