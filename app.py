"""Air Doodle Guesser — real-time webcam app using MediaPipe HandLandmarker.

Controls:
  - Index finger up only        : DRAW on the air canvas
  - Index and middle fingers up : PAUSE (lift the pen without clearing)
  - Any other pose / no hand    : IDLE (breaks the current stroke cleanly)

Keyboard shortcuts:
  - G : Guess the drawing (shows top 3 predictions with confidence %)
  - C : Clear the canvas and predictions
  - Q : Quit the application
"""

from pathlib import Path
from urllib.request import urlretrieve
import argparse
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import numpy as np
import torch

from model import DoodleCNN


MODEL_PATH = Path("checkpoints") / "best_model.pt"
HAND_MODEL_PATH = Path("checkpoints") / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# Drawing and preprocessing settings
DRAW_THICKNESS = 12       # Stroke width (px) on the webcam-sized canvas
SMOOTH_ALPHA = 0.45       # EMA weight for new fingertip point (lower = smoother)
TARGET_BOX_SIZE = 24      # Fits drawing in ~24x24 inside 28x28 (matches Quick, Draw!)
IMG_SIZE = 28

# MediaPipe 21-landmark skeleton connections for visualizing the detected hand
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                               # Palm base
]


def ensure_hand_model(path: Path = HAND_MODEL_PATH) -> Path:
    """Download the official MediaPipe HandLandmarker .task file if missing."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe HandLandmarker model to {path}...")
    urlretrieve(HAND_MODEL_URL, path)
    print("Download complete.")
    return path


def load_classifier(model_path: Path, device: torch.device) -> tuple[DoodleCNN, list[str]]:
    """Load the best trained DoodleCNN checkpoint and its class labels."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run train.py first."
        )
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    classes = list(checkpoint["classes"])
    model = DoodleCNN(num_classes=len(classes)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, classes


def is_finger_up(landmarks, tip_idx: int, pip_idx: int, margin: float = 0.025) -> bool:
    """Return True if a finger's tip is clearly above its middle (PIP) joint.

    Image y-coordinates increase downward, so 'up' means smaller y.
    """
    return landmarks[tip_idx].y < (landmarks[pip_idx].y - margin)


def detect_gesture(landmarks) -> str:
    """Classify the hand pose into DRAW, PAUSE, or IDLE."""
    index_up = is_finger_up(landmarks, tip_idx=8, pip_idx=6)
    middle_up = is_finger_up(landmarks, tip_idx=12, pip_idx=10)

    if index_up and not middle_up:
        return "DRAW"
    if index_up and middle_up:
        return "PAUSE"
    return "IDLE"


def preprocess_canvas(canvas: np.ndarray) -> np.ndarray | None:
    """Convert a webcam drawing canvas into a 28x28 Quick, Draw!-style bitmap.

    Steps:
      1. Crop tightly around the white strokes on black background.
      2. Pad into a square so the aspect ratio is preserved.
      3. Adjust stroke thickness proportionally so lines stay ~1.5 px wide
         after shrinking to 28x28 (similar to Quick, Draw! bitmaps).
      4. Resize to TARGET_BOX_SIZE x TARGET_BOX_SIZE using INTER_AREA.
      5. Center inside a 28x28 black image with padding and normalize contrast.
    """
    ys, xs = np.where(canvas > 0)
    if len(ys) == 0:
        return None

    y_min, y_max = ys.min(), ys.max()
    x_min, x_max = xs.min(), xs.max()
    crop = canvas[y_min : y_max + 1, x_min : x_max + 1]

    # Pad to a square canvas while preserving aspect ratio.
    h, w = crop.shape
    side = max(h, w)
    square = np.zeros((side, side), dtype=np.uint8)
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    square[y_off : y_off + h, x_off : x_off + w] = crop

    # Target stroke width in the cropped square so downsampling yields ~1.5 px.
    desired_stroke = max(1, int(round(side * 1.5 / TARGET_BOX_SIZE)))
    if desired_stroke > DRAW_THICKNESS:
        extra = desired_stroke - DRAW_THICKNESS
        kernel_size = extra if extra % 2 == 1 else extra + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        square = cv2.dilate(square, kernel, iterations=1)

    # Extra safety padding so thick strokes never touch the border before resizing.
    pad = max(1, int(round(side * 0.08)))
    square = cv2.copyMakeBorder(square, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

    # Shrink to TARGET_BOX_SIZE (24x24) with area averaging for clean anti-aliasing.
    resized = cv2.resize(
        square, (TARGET_BOX_SIZE, TARGET_BOX_SIZE), interpolation=cv2.INTER_AREA
    )

    # Center the resized drawing inside a 28x28 black canvas (2 px padding each side).
    output = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
    margin = (IMG_SIZE - TARGET_BOX_SIZE) // 2
    output[margin : margin + TARGET_BOX_SIZE, margin : margin + TARGET_BOX_SIZE] = resized

    # Stretch intensity so strokes match Quick, Draw!'s bright white lines (peak 255).
    max_val = output.max()
    if max_val > 0:
        output = np.clip((output.astype(np.float32) / max_val) * 255.0, 0, 255).astype(np.uint8)

    return output


def predict_top3(
    model: DoodleCNN, processed_img: np.ndarray, classes: list[str], device: torch.device
) -> list[tuple[str, float]]:
    """Run the CNN on a preprocessed 28x28 image and return top 3 (label, %) pairs."""
    tensor = torch.from_numpy(processed_img.astype(np.float32) / 255.0)
    tensor = tensor.unsqueeze(0).unsqueeze(0).to(device)  # Shape: (1, 1, 28, 28)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    top_indices = np.argsort(probs)[::-1][:3]
    return [(classes[idx], float(probs[idx] * 100.0)) for idx in top_indices]


def draw_hand_skeleton(frame: np.ndarray, landmarks, mode: str) -> None:
    """Draw hand landmarks and highlight the index fingertip."""
    h, w = frame.shape[:2]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, points[start_idx], points[end_idx], (180, 180, 180), 1, cv2.LINE_AA)

    for idx, pt in enumerate(points):
        cv2.circle(frame, pt, 3, (220, 220, 220), -1, cv2.LINE_AA)

    # Highlight index fingertip based on current mode.
    tip_color = (0, 255, 0) if mode == "DRAW" else (0, 200, 255) if mode == "PAUSE" else (160, 160, 160)
    cv2.circle(frame, points[8], 9, tip_color, 2, cv2.LINE_AA)
    cv2.circle(frame, points[8], 4, tip_color, -1, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    mode: str,
    predictions: list[tuple[str, float]],
    preview_28: np.ndarray | None,
    status_msg: str,
) -> None:
    """Render status bar, controls, top-3 predictions, and 28x28 preview."""
    h, w = frame.shape[:2]

    # Top bar background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 44), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    mode_color = (80, 255, 80) if mode == "DRAW" else (0, 210, 255) if mode == "PAUSE" else (180, 180, 180)
    cv2.putText(frame, f"MODE: {mode}", (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, mode_color, 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        "G: Guess | C: Clear | Q: Quit",
        (w - 280, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )

    if status_msg:
        cv2.putText(
            frame, status_msg, (14, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA
        )

    # Prediction card on the right side
    if predictions:
        card_w = 240
        card_x0 = w - card_w - 12
        card_y0 = 56
        card_h = 130 + (96 if preview_28 is not None else 0)

        overlay = frame.copy()
        cv2.rectangle(overlay, (card_x0, card_y0), (w - 12, card_y0 + card_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

        cv2.putText(
            frame, "Top 3 Guesses", (card_x0 + 12, card_y0 + 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
        )

        bar_max_w = card_w - 24
        for rank, (label, pct) in enumerate(predictions):
            row_y = card_y0 + 48 + rank * 28
            text = f"{rank + 1}. {label}: {pct:.1f}%"
            cv2.putText(
                frame, text, (card_x0 + 12, row_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA,
            )
            # Confidence bar underneath each prediction label
            bar_y = row_y + 5
            cv2.rectangle(frame, (card_x0 + 12, bar_y), (card_x0 + 12 + bar_max_w, bar_y + 6), (60, 60, 60), -1)
            fill_w = int(bar_max_w * (pct / 100.0))
            bar_color = (80, 220, 120) if rank == 0 else (90, 170, 255)
            cv2.rectangle(frame, (card_x0 + 12, bar_y), (card_x0 + 12 + fill_w, bar_y + 6), bar_color, -1)

        # Show what the CNN actually saw (upscaled 28x28 thumbnail)
        if preview_28 is not None:
            thumb_size = 76
            thumb = cv2.resize(preview_28, (thumb_size, thumb_size), interpolation=cv2.INTER_NEAREST)
            thumb_bgr = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
            tx = card_x0 + (card_w - thumb_size) // 2
            ty = card_y0 + 138
            cv2.rectangle(frame, (tx - 1, ty - 1), (tx + thumb_size + 1, ty + thumb_size + 1), (180, 180, 180), 1)
            frame[ty : ty + thumb_size, tx : tx + thumb_size] = thumb_bgr
            cv2.putText(
                frame, "CNN 28x28 input", (card_x0 + 60, ty + thumb_size + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Air Doodle Guesser webcam app")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_classifier(MODEL_PATH, device)
    hand_model_path = ensure_hand_model(HAND_MODEL_PATH)

    print(f"Loaded CNN on {device} with {len(classes)} classes:")
    print("  " + ", ".join(classes))

    # Configure MediaPipe Tasks API HandLandmarker in VIDEO mode.
    base_options = mp_python.BaseOptions(model_asset_path=str(hand_model_path))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam index {args.camera}. "
            "Check that a camera is connected and not used by another app."
        )

    canvas: np.ndarray | None = None
    smooth_pt: tuple[float, float] | None = None
    prev_draw_pt: tuple[int, int] | None = None
    predictions: list[tuple[str, float]] = []
    preview_28: np.ndarray | None = None
    status_msg = "Raise your index finger to draw! Press G to guess."
    start_time = time.monotonic()
    last_timestamp_ms = -1

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Failed to read frame from webcam; exiting.")
                    break

                # Mirror frame horizontally so left/right movement feels natural.
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]

                if canvas is None or canvas.shape != (h, w):
                    canvas = np.zeros((h, w), dtype=np.uint8)

                # Convert BGR (OpenCV) to SRGB (MediaPipe) and ensure monotonic timestamp.
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int((time.monotonic() - start_time) * 1000)
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1
                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                mode = "IDLE"

                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    mode = detect_gesture(landmarks)
                    draw_hand_skeleton(frame, landmarks, mode)

                    raw_x = landmarks[8].x * w
                    raw_y = landmarks[8].y * h

                    if mode == "DRAW":
                        # Exponential moving average smooths fingertip jitter.
                        if smooth_pt is None:
                            smooth_pt = (raw_x, raw_y)
                        else:
                            smooth_pt = (
                                SMOOTH_ALPHA * raw_x + (1.0 - SMOOTH_ALPHA) * smooth_pt[0],
                                SMOOTH_ALPHA * raw_y + (1.0 - SMOOTH_ALPHA) * smooth_pt[1],
                            )
                        curr_pt = (int(round(smooth_pt[0])), int(round(smooth_pt[1])))
                        if prev_draw_pt is not None:
                            cv2.line(canvas, prev_draw_pt, curr_pt, 255, DRAW_THICKNESS, cv2.LINE_AA)
                        else:
                            cv2.circle(canvas, curr_pt, DRAW_THICKNESS // 2, 255, -1, cv2.LINE_AA)
                        prev_draw_pt = curr_pt
                    else:
                        # Pause or idle: lift the pen and reset smoothing for the next stroke.
                        smooth_pt = None
                        prev_draw_pt = None
                else:
                    smooth_pt = None
                    prev_draw_pt = None

                # Overlay the white canvas strokes in bright cyan on the webcam display.
                stroke_mask = canvas > 0
                frame[stroke_mask] = (255, 235, 80)

                draw_hud(frame, mode, predictions, preview_28, status_msg)
                cv2.imshow("Air Doodle Guesser", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                if key in (ord("c"), ord("C")):
                    canvas.fill(0)
                    predictions = []
                    preview_28 = None
                    smooth_pt = None
                    prev_draw_pt = None
                    status_msg = "Canvas cleared."
                elif key in (ord("g"), ord("G")):
                    processed = preprocess_canvas(canvas)
                    if processed is None:
                        predictions = []
                        preview_28 = None
                        status_msg = "Draw something first, then press G."
                    else:
                        preview_28 = processed
                        predictions = predict_top3(model, processed, classes, device)
                        top_label, top_pct = predictions[0]
                        status_msg = f"Best guess: {top_label} ({top_pct:.1f}%)"
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
