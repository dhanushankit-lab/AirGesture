"""Train DoodleCNN from scratch on the Quick, Draw! dataset split.

Uses a GPU (CUDA) automatically if available, otherwise runs on CPU.
Saves the model checkpoint with the highest validation accuracy to
checkpoints/best_model.pt and plots training curves to
checkpoints/training_curves.png.
"""

from pathlib import Path
import argparse
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model import DoodleCNN, count_parameters


DATA_PATH = Path("data") / "quickdraw_split.npz"
CHECKPOINT_DIR = Path("checkpoints")
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model.pt"
CURVES_PATH = CHECKPOINT_DIR / "training_curves.png"
SEED = 42


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class QuickDrawDataset(Dataset):
    """Stores 28x28 uint8 images in memory and scales them to [0, 1] on access."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool = False) -> None:
        self.images = images
        self.labels = labels
        self.augment = augment

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img = self.images[idx].astype(np.float32) / 255.0

        # Small random shift (±2 px) during training helps tolerate slight
        # off-center drawings coming from the webcam canvas.
        if self.augment:
            dy = random.randint(-2, 2)
            dx = random.randint(-2, 2)
            if dy != 0 or dx != 0:
                shifted = np.zeros_like(img)
                src_y0 = max(0, -dy)
                src_y1 = 28 - max(0, dy)
                src_x0 = max(0, -dx)
                src_x1 = 28 - max(0, dx)
                dst_y0 = max(0, dy)
                dst_y1 = 28 - max(0, -dy)
                dst_x0 = max(0, dx)
                dst_x1 = 28 - max(0, -dx)
                shifted[dst_y0:dst_y1, dst_x0:dst_x1] = img[src_y0:src_y1, src_x0:src_x1]
                img = shifted

        tensor_img = torch.from_numpy(img).unsqueeze(0)  # Shape: (1, 28, 28)
        tensor_label = torch.tensor(self.labels[idx], dtype=torch.long)
        return tensor_img, tensor_label


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run one training or evaluation epoch and return (avg_loss, accuracy)."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += batch_size

    return total_loss / total, correct / total


def save_training_curves(history: dict[str, list[float]], out_path: Path) -> None:
    """Plot train/validation loss and accuracy curves."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    ax1.plot(epochs, history["val_loss"], marker="o", label="Val Loss")
    ax1.set_title("Loss per Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], marker="o", label="Train Acc")
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], marker="o", label="Val Acc")
    ax2.set_title("Accuracy per Epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DoodleCNN on Quick, Draw!")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=256, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    args = parser.parse_args()

    set_seed(SEED)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Run 'python download_data.py' first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data = np.load(DATA_PATH, allow_pickle=False)
    classes = [str(c) for c in data["classes"]]
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    print(f"Loaded {len(classes)} classes | train={len(y_train):,} | val={len(y_val):,}")

    train_ds = QuickDrawDataset(X_train, y_train, augment=True)
    val_ds = QuickDrawDataset(X_val, y_val, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = DoodleCNN(num_classes=len(classes)).to(device)
    print(f"Model parameters: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_val_acc = 0.0
    best_epoch = 0
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    start_total = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step(val_acc)
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        current_lr = optimizer.param_groups[0]["lr"]
        saved_note = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "best_val_acc": best_val_acc,
                    "best_epoch": best_epoch,
                    "history": history,
                },
                BEST_MODEL_PATH,
            )
            saved_note = "  *saved best*"

        print(
            f"Epoch {epoch:2d}/{args.epochs} ({elapsed:5.1f}s) | "
            f"lr={current_lr:.5f} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc * 100:5.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc * 100:5.2f}%{saved_note}",
            flush=True,
        )

    total_time = time.time() - start_total
    save_training_curves(history, CURVES_PATH)

    print(f"\nTraining finished in {total_time:.1f}s.")
    print(f"Best validation accuracy: {best_val_acc * 100:.2f}% (epoch {best_epoch})")
    print(f"Saved best model to:      {BEST_MODEL_PATH}")
    print(f"Saved training curves to: {CURVES_PATH}")


if __name__ == "__main__":
    main()
