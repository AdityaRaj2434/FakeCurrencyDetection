# Fake Currency Detection — Architecture Decision Records

## ADR-1: Original source preserved as built
The original desktop app (`currency-detection.py`) and preprocessing
script (`test.py`) are published exactly as written. Compatibility
for modern environments lives in a separate entry point
(`predict.py`) instead of edits to the original files.

## ADR-2: Trained weights run through a NumPy forward pass
The model was trained with Keras 2.3 / TensorFlow 1.14, which does
not install on modern Python. Rather than retraining, `predict.py`
loads the original trained weights from `model/model_weights.h5` and
runs the same CNN architecture (Conv2D → MaxPool → Conv2D → MaxPool →
Flatten → Dense → Softmax) with NumPy. Predictions therefore come
from the project's actual trained model.

## ADR-3: OpenCV channel order preserved
The original app reads images with OpenCV, which uses BGR channel
order. `predict.py` matches that ordering; measured on the labelled
dataset this is the difference between 62/68 and 53/68 correct.

## ADR-4: Original verdict rule kept
The desktop app maps output class 0 to **Fake** and any other class
to **Real**. The command-line predictor keeps the same rule so both
interfaces agree.

## ADR-5: Sample images instead of the full dataset
A small set of sample notes ships in `samples/` for immediate
testing. The full training dataset stays out of the repository to
keep clones light.

## ADR-6: Measured results reported with sample size
Accuracy figures in the README come from running the trained model
over the project's labelled dataset (68 images) and are reported
with their counts, not as standalone percentages.
