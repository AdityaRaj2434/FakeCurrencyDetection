"""Fake Currency Detection - Streamlit demo using the existing CNN in predict.py."""
import io

import streamlit as st
from PIL import Image

from predict import load_weights, predict

st.set_page_config(page_title="Fake Currency Detection", layout="centered")
st.title("Fake Currency Detection")
st.caption("CNN classifier by Aditya Raj - upload a photo of a currency note to classify it as Real or Fake. Demo trained on a small learning dataset; not for financial decisions.")


@st.cache_resource
def get_weights():
    return load_weights()


upload = st.file_uploader("Upload a currency note image", type=["png", "jpg", "jpeg"])
if upload is not None:
    data = upload.getvalue()
    st.image(Image.open(io.BytesIO(data)), caption=upload.name, use_container_width=True)
    try:
        label, confidence, probs = predict(io.BytesIO(data), get_weights())
    except Exception as exc:
        st.error("Prediction failed: " + str(exc))
    else:
        if label == "Real":
            st.success(label + " (" + format(confidence * 100, ".1f") + "% confidence)")
        else:
            st.error(label + " (" + format(confidence * 100, ".1f") + "% confidence)")
        st.write("Class probabilities (Fake, Real):", [round(float(p), 4) for p in probs])
else:
    st.info("Try a sample note image from the repository samples/ folder.")

st.divider()
st.markdown("Source: [github.com/AdityaRaj2434/FakeCurrencyDetection](https://github.com/AdityaRaj2434/FakeCurrencyDetection) - model accuracy on labelled dataset: 62/68 (91.2%).")
st.caption("Built by Aditya Raj")
