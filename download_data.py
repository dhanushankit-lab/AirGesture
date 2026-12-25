"""Download and prepare the Google Quick, Draw! 28x28 bitmap dataset.

Downloads up to 10,000 grayscale 28x28 images for each of 15 visually distinct
classes, splits them into train / validation / test sets (stratified per class),
and saves the result to data/quickdraw_split.npz. Also saves a visual preview
grid to data/sample_grid.png so you can inspect the drawings.
"""

from pathlib import Path
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
import io
import math

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so plotting works headless.
import matplotlib.pyplot as plt
import numpy as np


# 15 visually distinct Quick, Draw! classes (alphabetical order = fixed label IDs).
CLASSES = [
    "airplane",
    "apple",
    "car",
    "clock",
    "crown",
    "cup",
    "eyeglasses",
    "fish",
    "flower",
    "house",
    "ladder",
    "lightning",
    "star",
    "tree",
    "umbrella",
]

BASE_URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
SPLIT_PATH = DATA_DIR / "quickdraw_split.npz"
PREVIEW_PATH = DATA_DIR / "sample_grid.png"

MAX_SAMPLES_PER_CLASS = 10_000
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
# Remaining 0.10 goes to test.
SEED = 42
PIXELS_PER_IMAGE = 28 * 28


def read_npy_header(header_bytes: bytes) -> tuple[tuple[int, ...], bool, np.dtype, int]:
    """Parse a NumPy .npy header from the first chunk of a downloaded file."""
    stream = io.BytesIO(header_bytes)
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        shape, fortran_order, dtype = np.lib.format._read_array_header(stream, version)
    return shape, fortran_order, dtype, stream.tell()


def fetch_class_array(class_name: str, max_samples: int = MAX_SAMPLES_PER_CLASS) -> np.ndarray:
    """Download up to `max_samples` 28x28 drawings for one class.

    Uses an HTTP Range request so we only download the header plus the bytes we
    need (~8 MB per class instead of ~100-200 MB). Falls back to full download
    if the server ignores Range headers.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RAW_DIR / f"{class_name}.npy"

    if cache_path.exists():
        arr = np.load(cache_path)
        return arr[:max_samples]

    url = BASE_URL.format(quote(class_name))

    # Step 1: fetch the first 4 KB to read the .npy header (shape, dtype, offset).
    try:
        head_req = Request(url, headers={"Range": "bytes=0-4095"})
        with urlopen(head_req, timeout=30) as resp:
            head_bytes = resp.read()

        shape, fortran_order, dtype, data_offset = read_npy_header(head_bytes)
        if fortran_order or dtype != np.uint8 or len(shape) != 2 or shape[1] != PIXELS_PER_IMAGE:
            raise ValueError(f"Unexpected .npy format for {class_name}: {shape}, {dtype}")

        count = min(shape[0], max_samples)
        bytes_needed = count * PIXELS_PER_IMAGE
        end_byte = data_offset + bytes_needed - 1

        # Step 2: request only the image bytes we actually need.
        body_req = Request(url, headers={"Range": f"bytes={data_offset}-{end_byte}"})
        with urlopen(body_req, timeout=60) as resp:
            status = getattr(resp, "status", 200)
            if status != 206:
                raise ValueError(f"Server did not honor Range request (HTTP {status})")
            raw_bytes = resp.read()

        if len(raw_bytes) != bytes_needed:
            raise ValueError(
                f"Incomplete download for {class_name}: got {len(raw_bytes)}/{bytes_needed} bytes"
            )

        arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(count, 28, 28).copy()
        np.save(cache_path, arr)
        return arr

    except (URLError, ValueError, OSError) as exc:
        print(f"  Range download failed for '{class_name}' ({exc}); downloading full file...")
        with urlopen(url, timeout=120) as resp:
            full_bytes = resp.read()
        arr = np.load(io.BytesIO(full_bytes))
        arr = arr[:max_samples].reshape(-1, 28, 28).astype(np.uint8)
        np.save(cache_path, arr)
        return arr


def save_preview_grid(images: np.ndarray, labels: np.ndarray, classes: list[str]) -> None:
    """Save a grid showing 5 sample drawings per class for quick visual checking."""
    samples_per_row = 5
    num_classes = len(classes)
    fig, axes = plt.subplots(
        num_classes,
        samples_per_row,
        figsize=(samples_per_row * 1.4, num_classes * 1.3),
    )

    for class_idx, class_name in enumerate(classes):
        class_imgs = images[labels == class_idx][:samples_per_row]
        for col in range(samples_per_row):
            ax = axes[class_idx, col]
            ax.imshow(class_imgs[col], cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(class_name, rotation=0, ha="right", va="center", fontsize=9)

    fig.suptitle("Quick, Draw! Sample Drawings (5 per class)", fontsize=12)
    fig.tight_layout(rect=[0.08, 0, 1, 0.98])
    fig.savefig(PREVIEW_PATH, dpi=140)
    plt.close(fig)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    X_train_parts, y_train_parts = [], []
    X_val_parts, y_val_parts = [], []
    X_test_parts, y_test_parts = [], []

    print(f"Preparing {len(CLASSES)} classes (up to {MAX_SAMPLES_PER_CLASS:,} images each)...")
    for label, class_name in enumerate(CLASSES):
        print(f"[{label + 1:2d}/{len(CLASSES)}] {class_name}...")
        imgs = fetch_class_array(class_name, MAX_SAMPLES_PER_CLASS)

        # Shuffle within each class using a fixed seed so splits are reproducible.
        perm = rng.permutation(len(imgs))
        imgs = imgs[perm]

        n_total = len(imgs)
        n_train = int(math.floor(n_total * TRAIN_RATIO))
        n_val = int(math.floor(n_total * VAL_RATIO))

        X_train_parts.append(imgs[:n_train])
        y_train_parts.append(np.full(n_train, label, dtype=np.int64))

        X_val_parts.append(imgs[n_train : n_train + n_val])
        y_val_parts.append(np.full(n_val, label, dtype=np.int64))

        X_test_parts.append(imgs[n_train + n_val :])
        y_test_parts.append(np.full(n_total - n_train - n_val, label, dtype=np.int64))

        print(f"    total={n_total:,} | train={n_train:,} val={n_val:,} test={n_total - n_train - n_val:,}")

    # Concatenate and shuffle each split across classes.
    def concat_and_shuffle(x_parts: list[np.ndarray], y_parts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        x = np.concatenate(x_parts, axis=0)
        y = np.concatenate(y_parts, axis=0)
        order = rng.permutation(len(y))
        return x[order], y[order]

    X_train, y_train = concat_and_shuffle(X_train_parts, y_train_parts)
    X_val, y_val = concat_and_shuffle(X_val_parts, y_val_parts)
    X_test, y_test = concat_and_shuffle(X_test_parts, y_test_parts)

    np.savez_compressed(
        SPLIT_PATH,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        classes=np.array(CLASSES),
    )

    save_preview_grid(X_train, y_train, CLASSES)

    print("\nDataset ready!")
    print(f"  Saved split:   {SPLIT_PATH} ({SPLIT_PATH.stat().st_size / (1024 * 1024):.1f} MB)")
    print(f"  Saved preview: {PREVIEW_PATH}")
    print(f"  Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")
    print(f"  Pixel range: min={X_train.min()}, max={X_train.max()}, dtype={X_train.dtype}")


if __name__ == "__main__":
    main()
