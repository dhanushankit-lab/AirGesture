"""Evaluate the best trained DoodleCNN on the held-out test set.

Prints overall test accuracy, per-class accuracy, and the most common
misclassifications, and saves a confusion matrix heatmap to confusion_matrix.png.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from model import DoodleCNN


DATA_PATH = Path("data") / "quickdraw_split.npz"
BEST_MODEL_PATH = Path("checkpoints") / "best_model.pt"
CONFUSION_MATRIX_PATH = Path("confusion_matrix.png")
BATCH_SIZE = 512


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Build a (num_classes, num_classes) confusion matrix using NumPy."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def save_confusion_matrix(
    cm: np.ndarray, classes: list[str], overall_acc: float, out_path: Path
) -> None:
    """Save a row-normalized confusion matrix heatmap with raw counts."""
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Fraction of true class")

    ticks = np.arange(len(classes))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(classes, fontsize=9)
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    ax.set_title(
        f"Air Doodle Guesser — Test Confusion Matrix (Accuracy: {overall_acc * 100:.2f}%)",
        fontsize=12,
    )

    # Write integer counts inside each cell for readability.
    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm[i, j]
            if val == 0:
                continue
            text_color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=text_color, fontsize=7)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Run download_data.py first.")
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found at {BEST_MODEL_PATH}. Run train.py first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(BEST_MODEL_PATH, map_location=device, weights_only=True)
    classes = list(checkpoint["classes"])

    data = np.load(DATA_PATH, allow_pickle=False)
    X_test = data["X_test"].astype(np.float32) / 255.0
    y_test = data["y_test"].astype(np.int64)

    test_tensor = torch.from_numpy(X_test).unsqueeze(1)  # (N, 1, 28, 28)
    label_tensor = torch.from_numpy(y_test)
    loader = DataLoader(TensorDataset(test_tensor, label_tensor), batch_size=BATCH_SIZE, shuffle=False)

    model = DoodleCNN(num_classes=len(classes)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    preds_list = []
    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            logits = model(images)
            preds_list.append(logits.argmax(dim=1).cpu().numpy())

    y_pred = np.concatenate(preds_list, axis=0)
    overall_acc = float((y_pred == y_test).mean())
    cm = compute_confusion_matrix(y_test, y_pred, num_classes=len(classes))

    print(f"Checkpoint: {BEST_MODEL_PATH} (best val epoch {checkpoint['best_epoch']}, "
          f"val acc {checkpoint['best_val_acc'] * 100:.2f}%)")
    print(f"Test samples: {len(y_test):,}")
    print(f"Overall Test Accuracy: {overall_acc * 100:.2f}%\n")

    print("Per-class test accuracy:")
    for idx, name in enumerate(classes):
        total_cls = cm[idx].sum()
        correct_cls = cm[idx, idx]
        acc_cls = (correct_cls / total_cls) * 100 if total_cls > 0 else 0.0
        print(f"  {name:<12s}: {acc_cls:5.2f}% ({correct_cls}/{total_cls})")

    # Find the top 5 most common mistakes (off-diagonal cells).
    mistakes = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                mistakes.append((cm[i, j], classes[i], classes[j]))
    mistakes.sort(reverse=True)

    print("\nTop 5 most confused pairs (true -> predicted):")
    for count, true_cls, pred_cls in mistakes[:5]:
        print(f"  {true_cls:<12s} -> {pred_cls:<12s}: {count} errors")

    save_confusion_matrix(cm, classes, overall_acc, CONFUSION_MATRIX_PATH)
    print(f"\nSaved confusion matrix to: {CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    main()
