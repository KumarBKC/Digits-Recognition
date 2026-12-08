"""Visualisation utilities — training curves, confusion matrix, sample predictions."""

from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend (safe for servers)
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from torch.utils.data import DataLoader

sns.set_theme(style="whitegrid", palette="muted")


def plot_history(history: Dict[str, List[float]], save_path: str = "training_curves.png") -> None:
    """Plot train / val loss, accuracy, and learning rate curves.

    Args:
        history: Dict with keys ``train_loss``, ``val_loss``, ``train_acc``,
            ``val_acc``, and optionally ``lr`` for learning rate tracking.
        save_path: Where to save the figure.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    # Epoch of best validation accuracy
    best_idx = int(np.argmax(history["val_acc"]))
    best_epoch = best_idx + 1
    best_val_acc_pct = history["val_acc"][best_idx] * 100

    has_lr = "lr" in history and len(history["lr"]) > 0
    n_cols = 3 if has_lr else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 5))
    ax_loss, ax_acc = axes[0], axes[1]

    # Loss
    ax_loss.plot(epochs, history["train_loss"], label="Train loss")
    ax_loss.plot(epochs, history["val_loss"], label="Val loss")
    ax_loss.axvline(x=best_epoch, color="gray", linestyle="--", alpha=0.7,
                    label=f"Best epoch ({best_epoch})")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.set_title("Loss Curves")
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.3)

    # Accuracy
    ax_acc.plot(epochs, [a * 100 for a in history["train_acc"]], label="Train acc")
    ax_acc.plot(epochs, [a * 100 for a in history["val_acc"]], label="Val acc")
    ax_acc.axvline(x=best_epoch, color="gray", linestyle="--", alpha=0.7,
                   label=f"Best epoch ({best_epoch})")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_title("Accuracy Curves")
    ax_acc.legend()
    ax_acc.grid(True, alpha=0.3)

    # Learning rate schedule
    if has_lr:
        ax_lr = axes[2]
        ax_lr.plot(epochs, history["lr"], color="#e74c3c", linewidth=1.5, label="LR")
        ax_lr.axvline(x=best_epoch, color="gray", linestyle="--", alpha=0.7,
                      label=f"Best epoch ({best_epoch})")
        ax_lr.set_xlabel("Epoch")
        ax_lr.set_ylabel("Learning Rate")
        ax_lr.set_title("Learning Rate Schedule")
        ax_lr.set_yscale("log")
        ax_lr.legend()
        ax_lr.grid(True, alpha=0.3)

    plt.suptitle(
        f"Training History — best val acc {best_val_acc_pct:.1f}% @ epoch {best_epoch}",
        fontsize=14,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f"Saved training curves -> {save_path}")


def plot_confusion_matrix(
    model: Optional[torch.nn.Module] = None,
    val_loader: Optional[DataLoader] = None,
    device: Optional[torch.device] = None,
    save_path: str = "confusion_matrix.png",
    cm: Optional[np.ndarray] = None,
) -> None:
    """Compute (if not provided) and plot a normalised 10×10 confusion matrix.

    Args:
        model: Trained DigitCNN (required if ``cm`` is None).
        val_loader: Validation DataLoader (required if ``cm`` is None).
        device: Torch device (required if ``cm`` is None).
        save_path: Output PNG path.
        cm: Optional precomputed 10×10 confusion matrix array.
    """
    if cm is None:
        if model is None or val_loader is None or device is None:
            raise ValueError("Provide either 'cm' or ('model', 'val_loader', 'device').")

        from sklearn.metrics import confusion_matrix as sk_cm

        model.eval()
        all_preds: List[int] = []
        all_labels: List[int] = []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                logits = model(images)
                preds = logits.argmax(dim=1).cpu().tolist()
                all_preds.extend(preds)
                all_labels.extend(labels.tolist())

        cm = sk_cm(all_labels, all_preds, labels=list(range(10)))

    # Normalise row-wise (recall per class)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(9, 8))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=list(range(10)),
        yticklabels=list(range(10)),
        ax=ax,
        vmin=0.0,
        vmax=1.0,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix (row-normalised)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f"Saved confusion matrix -> {save_path}")


def plot_sample_predictions(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    n_samples: int = 16,
    save_path: str = "sample_predictions.png",
) -> None:
    """Visualize model predictions on a grid of sample images.

    Correct predictions are shown with green titles, incorrect ones
    with red titles and the true label.

    Args:
        model: Trained DigitCNN in eval mode.
        val_loader: Validation DataLoader.
        device: Torch device.
        n_samples: Number of samples to display (default 16).
        save_path: Output PNG path.
    """
    model.eval()
    images_collected: List[torch.Tensor] = []
    labels_collected: List[int] = []

    with torch.no_grad():
        for images, labels in val_loader:
            images_collected.append(images)
            labels_collected.extend(labels.tolist())
            if len(labels_collected) >= n_samples:
                break

    all_images = torch.cat(images_collected, dim=0)[:n_samples]
    all_labels = labels_collected[:n_samples]

    all_images_dev = all_images.to(device, non_blocking=True)
    with torch.no_grad():
        logits = model(all_images_dev)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1).cpu().tolist()
        confs = probs.max(dim=1).values.cpu().tolist()

    cols = 4
    rows = (n_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.5 * rows))
    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for i in range(n_samples):
        ax = axes_flat[i]
        img = all_images[i].squeeze(0).numpy()
        ax.imshow(img, cmap="gray")
        ax.axis("off")

        pred, true, conf = preds[i], all_labels[i], confs[i]
        if pred == true:
            ax.set_title(f"Pred: {pred} ({conf:.0%})", color="green", fontsize=10)
        else:
            ax.set_title(f"Pred: {pred} (True: {true})\n{conf:.0%}", color="red", fontsize=10)

    # Hide unused axes
    for j in range(n_samples, len(axes_flat)):
        axes_flat[j].axis("off")

    plt.suptitle("Sample Predictions", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close(fig)
    print(f"Saved sample predictions -> {save_path}")
