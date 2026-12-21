# Fake Currency Detection

![Fake Currency Detection — Real or Fake from a photo](assets/fake-currency-cover.png)

A convolutional neural network that classifies currency note images as
**Real** or **Fake**, built with Python, OpenCV image preprocessing, and
Keras. Upload a photo of a note and the model returns its verdict with a
confidence score.

## Results

![Dataset and measured results](assets/screenshots/dataset-model-summary.png)

| ₹100 note | ₹500 note |
|---|---|
| ![Real 100](assets/screenshots/result-100.png) | ![Real 500](assets/screenshots/result-500.png) |

| ₹10 note | US dollar note |
|---|---|
| ![Real 10](assets/screenshots/result-10.png) | ![USD flagged](assets/screenshots/result-usd.png) |

On the project's labelled dataset (68 images: 64 real, 4 fake), the
trained model classifies **62 of 68 images correctly (91.2%)** —
60/64 real notes and 2/4 fake notes.

New here? Start with the **[FAQ](FAQ.md)** — plain-English answers to
how a computer can tell real vs fake from a photo, how accurate this
is, where it can be used, and how to try it yourself.

## What it is

This is a solo project I built while learning image processing and
deep learning. It explores a practical question: can a small CNN learn
the visual patterns that separate genuine currency notes from fake
ones? The project covers the full pipeline — dataset preparation with
OpenCV, CNN training in Keras, and a desktop interface for testing
note images.

## How it works

```mermaid
flowchart LR
    A[Note image] --> B[OpenCV preprocessing<br/>resize 64×64, BGR]
    B --> C[Conv2D 32 filters<br/>ReLU + MaxPool]
    C --> D[Conv2D 32 filters<br/>ReLU + MaxPool]
    D --> E[Flatten]
    E --> F[Dense 256<br/>ReLU]
    F --> G[Softmax output]
    G --> H{Class 0?}
    H -->|Yes| I[Fake]
    H -->|No| J[Real]
```

- **Preprocessing (`test.py`)** — dataset images are resized and
  colour-segmented with OpenCV k-means clustering to build the
  training features.
- **Model (`model/model.json` + `model/model_weights.h5`)** — a
  Keras CNN: two convolution + max-pooling blocks (32 filters each),
  a 256-unit dense layer, and a softmax output layer, trained with
  Adam and categorical cross-entropy.
- **Desktop app (`currency-detection.py`)** — the original Tkinter
  interface: load the dataset, generate/load the CNN model, upload a
  test image, and see the verdict drawn on the note, plus an
  accuracy/loss graph.
- **Command line (`predict.py`)** — runs the same trained weights on
  any modern Python install with a lightweight NumPy forward pass, no
  legacy TensorFlow needed.

## System design

| Use case diagram | Sequence diagram |
|---|---|
| ![Use case diagram](assets/diagrams/uml-use-case-diagram.png) | ![Sequence diagram](assets/diagrams/uml-sequence-diagram.png) |

## Dataset

The training set contains labelled note images in two classes —
**Real** and **Fake** — including Indian denominations (₹10, ₹100,
₹500) and processed variants (contrast-balanced and sharpened
versions) used for augmentation. A few sample images are included in
`samples/` so you can try the model immediately.

## How to run

### Prerequisites

- Python 3.9 or newer
- pip

### Step 1 — Clone the repository

```bash
git clone https://github.com/AdityaRaj2434/FakeCurrencyDetection.git
cd FakeCurrencyDetection
```

### Step 2 — Create and activate a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Predict on a note image

```bash
python predict.py samples/real-100.png
python predict.py samples/real-500.jpg samples/usd.jpg
```

Output:

```text
real-100.png: Real (100.0% confidence)
real-500.jpg: Real (99.9% confidence)
usd.jpg: Fake (92.5% confidence)
```

### Original desktop app

The original Tkinter application is preserved as
`currency-detection.py`. It was built against Keras 2.3 /
TensorFlow 1.14 (see `CNNGB.txt` for the original environment) and
offers dataset loading, model generation, image prediction, and the
training accuracy/loss graph in one window.

## Project structure

```text
currency-detection.py   original Tkinter desktop app
test.py                 original dataset preprocessing (OpenCV k-means)
predict.py              command-line prediction with the trained weights
model/model.json        CNN architecture
model/model_weights.h5  trained CNN weights
samples/                sample note images to try
assets/                 prediction visuals and design diagrams
FAQ.md                  plain-English questions and answers
decision.md             architecture decision records
securityaudit.md        security audit notes
CNNGB.txt               original environment reference
```

## Notes

- The model was trained on a small learning dataset, so treat its
  verdicts as a demonstration of the approach rather than a
  production-grade counterfeit detector.
- Predictions follow the original app's rule: output class 0 means
  **Fake**, any other class means **Real**.

## Fork & collaborate

Interested in computer vision or currency authentication? You are
welcome to fork this project and build on it — a bigger dataset, more
denominations, or a mobile interface would all be great directions.
Please credit **Aditya Raj** with a link back to
[github.com/AdityaRaj2434/FakeCurrencyDetection](https://github.com/AdityaRaj2434/FakeCurrencyDetection).
Questions or ideas? Open an issue on the repository — happy to help.

---

**Aditya Raj** · [Portfolio](https://adityaraj2434.github.io/aditya-portfolio/) · [GitHub](https://github.com/AdityaRaj2434)
