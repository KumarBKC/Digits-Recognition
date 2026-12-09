from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
)

from models.cnn_model import NUM_CLASSES


class MetricsTracker:
    """Accumulate predictions across batches and compute epoch-level metrics.

    Optionally stores raw logits so that top-K accuracy can be computed
    without re-running inference.
    """

    def __init__(self, track_logits: bool = False):
        self._all_preds: List[int] = []
        self._all_labels: List[int] = []
        self._track_logits = track_logits
        self._all_logits: List[np.ndarray] = []

    def update(
        self,
        preds_tensor: torch.Tensor,
        labels_tensor: torch.Tensor,
        logits_tensor: Optional[torch.Tensor] = None,
    ) -> None:
        """Append batch predictions and ground-truth labels."""
        self._all_preds.extend(preds_tensor.cpu().tolist())
        self._all_labels.extend(labels_tensor.cpu().tolist())
        if self._track_logits and logits_tensor is not None:
            self._all_logits.append(logits_tensor.detach().cpu().numpy())

    def reset(self) -> None:
        """Clear accumulated state between epochs."""
        self._all_preds = []
        self._all_labels = []
        self._all_logits = []

    def top_k_accuracy(self, k: int = 5) -> float:
        """Compute top-K accuracy from stored logits (returns 0.0 if untracked)."""
        if not self._all_logits or not self._all_labels:
            return 0.0
        logits = np.concatenate(self._all_logits, axis=0)
        labels = np.array(self._all_labels)
        top_k_preds = np.argsort(logits, axis=1)[:, -k:]
        correct = np.any(top_k_preds == labels[:, None], axis=1)
        return float(correct.mean())

    def compute(self) -> Dict:
        """Compute evaluation metrics over accumulated predictions."""
        class_labels = list(range(NUM_CLASSES))
        preds = np.array(self._all_preds, dtype=np.int64)
        labels = np.array(self._all_labels, dtype=np.int64)

        if len(labels) == 0:
            return {
                "accuracy": 0.0,
                "error_rate": 0.0,
                "per_class_accuracy": [0.0] * NUM_CLASSES,
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0,
                "weighted_precision": 0.0,
                "weighted_recall": 0.0,
                "weighted_f1": 0.0,
                "cohen_kappa": 0.0,
                "mcc": 0.0,
                "per_class_f1": [0.0] * NUM_CLASSES,
                "confusion_matrix": np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64),
                "classification_report": "",
                "total_samples": 0,
                "total_errors": 0,
            }

        overall_acc = float((preds == labels).mean())
        total_errors = int((preds != labels).sum())
        cm = confusion_matrix(labels, preds, labels=class_labels)

        row_sums = cm.sum(axis=1)
        per_class_acc = [
            float(cm[cls, cls] / row_sums[cls]) if row_sums[cls] > 0 else 0.0
            for cls in class_labels
        ]

        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            labels, preds, labels=class_labels, average="macro", zero_division=0
        )
        weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
            labels, preds, labels=class_labels, average="weighted", zero_division=0
        )
        _, _, per_class_f1_arr, _ = precision_recall_fscore_support(
            labels, preds, labels=class_labels, average=None, zero_division=0
        )

        kappa = float(cohen_kappa_score(labels, preds))
        mcc = float(matthews_corrcoef(labels, preds))
        report = classification_report(
            labels,
            preds,
            labels=class_labels,
            target_names=[str(d) for d in class_labels],
            zero_division=0,
        )

        result: Dict = {
            "accuracy": overall_acc,
            "error_rate": 1.0 - overall_acc,
            "per_class_accuracy": per_class_acc,
            "precision": float(macro_p),
            "recall": float(macro_r),
            "f1_score": float(macro_f1),
            "weighted_precision": float(weighted_p),
            "weighted_recall": float(weighted_r),
            "weighted_f1": float(weighted_f1),
            "cohen_kappa": kappa,
            "mcc": mcc,
            "per_class_f1": per_class_f1_arr.tolist(),
            "confusion_matrix": cm,
            "classification_report": report,
            "total_samples": int(len(labels)),
            "total_errors": total_errors,
        }

        if self._all_logits:
            result["top3_accuracy"] = self.top_k_accuracy(3)
            result["top5_accuracy"] = self.top_k_accuracy(5)

        return result
