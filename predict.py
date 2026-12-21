"""Command-line prediction for the Fake Currency Detection CNN.

Runs the project's original trained Keras weights (model/model_weights.h5,
architecture in model/model.json) with a small NumPy forward pass, so the
model works on any modern Python without a legacy TensorFlow install.
The original desktop app is currency-detection.py.

Usage:
    python predict.py path/to/note.jpg [more images...]
"""

import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent



def load_weights():
    weights = {}
    with h5py.File(BASE / "model" / "model_weights.h5", "r") as f:
        for layer in ("conv2d_1", "conv2d_2", "dense_1", "dense_2"):
            weights[layer] = (
                f[f"{layer}/{layer}/kernel:0"][...],
                f[f"{layer}/{layer}/bias:0"][...],
            )
    return weights


def conv2d(x, kernel, bias):
    """Valid-padding 3x3 convolution, channels-last (Keras Conv2D)."""
    h, w, _ = x.shape
    kh, kw, _, filters = kernel.shape
    oh, ow = h - kh + 1, w - kw + 1
    windows = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(0, 1))
    # windows: (oh, ow, channels, kh, kw) -> (oh, ow, kh, kw, channels)
    windows = windows.transpose(0, 1, 3, 4, 2).reshape(oh * ow, kh * kw * x.shape[2])
    out = windows @ kernel.reshape(-1, filters) + bias
    return out.reshape(oh, ow, filters)


def maxpool2d(x):
    h, w, c = x.shape
    return x[: h // 2 * 2, : w // 2 * 2].reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))


def relu(x):
    return np.maximum(x, 0)


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def predict(image_path, weights):
    img = Image.open(image_path).convert("RGB").resize((64, 64))
    # Original app reads images with OpenCV (BGR channel order); match it.
    x = np.asarray(img, dtype=np.float32)[:, :, ::-1] / 255.0
    x = relu(conv2d(x, *weights["conv2d_1"]))
    x = maxpool2d(x)
    x = relu(conv2d(x, *weights["conv2d_2"]))
    x = maxpool2d(x)
    x = x.reshape(-1)
    x = relu(x @ weights["dense_1"][0] + weights["dense_1"][1])
    probs = softmax(x @ weights["dense_2"][0] + weights["dense_2"][1])
    cls = int(np.argmax(probs))
    # Original app rule: class 0 is Fake, any other class is Real.
    label = "Fake" if cls == 0 else "Real"
    return label, float(probs[cls]), probs


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    weights = load_weights()
    for path in argv:
        label, confidence, _ = predict(path, weights)
        print(f"{Path(path).name}: {label} ({confidence * 100:.1f}% confidence)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
