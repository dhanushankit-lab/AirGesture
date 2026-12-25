# Air Doodle Guesser

**Author:** [NAME]  
**Registration Number:** [NUMBER]

## Description

Air Doodle Guesser lets users draw simple sketches in mid-air using an index finger in front of a webcam. MediaPipe HandLandmarker tracks the fingertip while OpenCV smooths and preprocesses the strokes to match Google's Quick, Draw! format. A compact PyTorch CNN trained from scratch classifies 15 doodle categories and displays the top three predictions with confidence percentages.

## Demo

![Air Doodle Guesser Demo](demo.gif)  
*(Placeholder: replace `demo.gif` with a recorded GIF of the live webcam app.)*

## Tools Used

- **Python** 3.14.8
- **PyTorch** 2.16.0 (CPU build used for training; CUDA used automatically if available)
- **OpenCV** (`opencv-python==5.1.0.95`)
- **MediaPipe** (`mediapipe==1.5.0`, Tasks API `HandLandmarker`)
- **NumPy** (`numpy==2.5.5`)
- **Matplotlib** (`matplotlib==3.11.2`)

## Project Structure

- `download_data.py` — Downloads up to 10,000 28×28 bitmaps per class, performs a stratified 80/10/10 split, saves `data/quickdraw_split.npz`, and creates `data/sample_grid.png`.
- `model.py` — Defines `DoodleCNN` (3 convolutional blocks + 2 linear layers, 242,639 trainable parameters).
- `train.py` — Trains `DoodleCNN` from scratch with ±2 px random shift augmentation, saves the best validation checkpoint to `checkpoints/best_model.pt`, and plots `checkpoints/training_curves.png`.
- `evaluate.py` — Evaluates `checkpoints/best_model.pt` on the held-out test set, prints overall and per-class accuracy, and saves `confusion_matrix.png`.
- `app.py` — Real-time webcam drawing app with MediaPipe `HandLandmarker`, EMA fingertip smoothing, Quick, Draw!-style preprocessing, and top-3 prediction overlay.
- `requirements.txt` — Pinned package versions.
- `.gitignore` — Excludes dataset files, checkpoints, and cache artifacts.

## Setup and Run

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Download and split the dataset (15 classes, 150,000 images total)
python download_data.py

# 4. Train the CNN (uses GPU if available, otherwise CPU)
python train.py --epochs 10 --batch-size 256

# 5. Evaluate on the held-out test set and generate confusion_matrix.png
python evaluate.py

# 6. Run the webcam app
python app.py
```

### Webcam App Controls

- **Index finger up only:** Draw
- **Index and middle fingers up:** Pause (lift pen without clearing)
- **`G`:** Guess the drawing (displays top 3 guesses and confidence percentages)
- **`C`:** Clear the canvas
- **`Q`:** Quit

*(On first run, `app.py` automatically downloads `checkpoints/hand_landmarker.task` from MediaPipe's official model host if it is not already present.)*

## Actual Results

### Dataset

15 visually distinct Quick, Draw! classes (10,000 images each, 150,000 total; seed `42`):

`airplane`, `apple`, `car`, `clock`, `crown`, `cup`, `eyeglasses`, `fish`, `flower`, `house`, `ladder`, `lightning`, `star`, `tree`, `umbrella`

- **Train:** 120,000 (8,000 per class)
- **Validation:** 15,000 (1,000 per class)
- **Test:** 15,000 (1,000 per class)

*(Note: `heart` was not available in the Quick, Draw! numpy bitmap bucket, so `flower` was used instead.)*

### Training (CPU, 10 epochs, batch size 256, Adam lr=0.001)

- **Model size:** 242,639 trainable parameters
- **Total training time:** 429.1 s (~7.2 min) on CPU
- **Best validation accuracy:** **95.60%** (epoch 10, val loss `0.1551`, train acc `95.10%`, train loss `0.1728`)

### Test Set Evaluation (15,000 held-out images)

- **Overall test accuracy:** **95.59%**

| Class | Test Accuracy | Correct / Total |
| :--- | :---: | :---: |
| airplane | 95.90% | 959 / 1000 |
| apple | 96.70% | 967 / 1000 |
| car | 96.90% | 969 / 1000 |
| clock | 97.80% | 978 / 1000 |
| crown | 95.80% | 958 / 1000 |
| cup | 95.60% | 956 / 1000 |
| eyeglasses | 92.20% | 922 / 1000 |
| fish | 91.60% | 916 / 1000 |
| flower | 93.80% | 938 / 1000 |
| house | 97.90% | 979 / 1000 |
| ladder | 98.50% | 985 / 1000 |
| lightning | 93.90% | 939 / 1000 |
| star | 95.20% | 952 / 1000 |
| tree | 95.40% | 954 / 1000 |
| umbrella | 96.70% | 967 / 1000 |

**Top 5 most confused pairs (true → predicted):**
1. `fish` → `airplane` (37 errors)
2. `flower` → `tree` (30 errors)
3. `eyeglasses` → `cup` (29 errors)
4. `star` → `airplane` (23 errors)
5. `cup` → `ladder` (18 errors)

![Confusion Matrix](confusion_matrix.png)

## Limitations

- Trained on only 15 categories, so any other doodle will still be mapped to one of those 15 classes.
- Quick, Draw! drawings are drawn with a mouse/touchscreen, while air-drawn sketches are typically shakier and more distorted (domain shift), which can lower live accuracy compared to the 95.59% test score.
- The simple tip-vs-PIP gesture rule assumes an upright hand facing the camera; tilting the hand or poor lighting can cause tracking loss or missed gestures.
- Only one hand is tracked at a time (`num_hands=1`).
- Live interactive webcam capture has not yet been tested end-to-end on a physical camera in this environment; `HandLandmarker` initialization, gesture rules, HUD rendering, and preprocessing + CNN inference were verified programmatically on synthetic canvas drawings.

## Credits

- **Dataset:** Google Creative Lab — [Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset) (28×28 grayscale numpy bitmaps, CC BY 4.0).
- **Hand Tracking:** Google — [MediaPipe HandLandmarker](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker) (Tasks API).
