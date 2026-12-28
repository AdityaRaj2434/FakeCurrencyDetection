"""Fake Currency Detection - Streamlit demo using the existing CNN in predict.py.

Explainability: the model is a pure-NumPy CNN (no TensorFlow), so Grad-CAM is
not available. Instead we use occlusion sensitivity: a grey patch is slid
over the note (in the model's 64x64 input space) and we measure how much the
Real/Fake score drops when each region is covered. The regions whose removal
hurts the score most are circled on the note, and every circle gets a
matching plain-language explanation below the image. This shows where the
model focused - it is not forensic proof of genuine or counterfeit.
"""
import base64
import io
import math
import time
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

from predict import load_weights, predict

MODEL_SIZE = 64          # predict.py resizes every note to 64x64
PATCH = 16               # occluding patch size, in model pixels
STRIDE = 8               # patch step, in model pixels
SAMPLES = {
    "Sample: real Rs.100 note": "samples/real-100.png",
    "Sample: real Rs.500 note": "samples/real-500.jpg",
    "Sample: US dollar (flagged as fake)": "samples/usd.jpg",
}

st.set_page_config(page_title="Fake Currency Detection", layout="centered")


@st.cache_resource
def get_weights():
    return load_weights()


def verdict_score(probs, label):
    """Binary score for the verdict. Class 0 is Fake; every other class is Real."""
    fake = float(probs[0])
    return fake if label == "Fake" else 1.0 - fake


def occlusion_drops(image, weights, label, base_score):
    """Slide a grey patch over the note; return score drop per patch position."""
    small = image.resize((MODEL_SIZE, MODEL_SIZE))
    mean_colour = tuple(int(c) for c in np.asarray(small).reshape(-1, 3).mean(axis=0))
    positions = list(range(0, MODEL_SIZE - PATCH + 1, STRIDE))
    drops = np.zeros((len(positions), len(positions)))
    for row, y in enumerate(positions):
        for col, x in enumerate(positions):
            covered = small.copy()
            ImageDraw.Draw(covered).rectangle(
                [x, y, x + PATCH - 1, y + PATCH - 1], fill=mean_colour)
            buf = io.BytesIO()
            covered.save(buf, format="PNG")
            buf.seek(0)
            _, _, probs = predict(buf, weights)
            drops[row, col] = base_score - verdict_score(probs, label)
    return drops, positions


def top_regions(drops, positions, limit=3):
    """Pick up to `limit` strong, non-overlapping regions (centres in 64x64 space)."""
    cells = sorted(
        ((float(drops[r, c]), positions[c] + PATCH / 2, positions[r] + PATCH / 2)
         for r in range(len(positions)) for c in range(len(positions))),
        reverse=True)
    if not cells:
        return []
    threshold = max(0.005, 0.35 * cells[0][0])
    chosen = []
    for drop, cx, cy in cells:
        if drop < threshold and chosen:
            break
        if all(math.hypot(cx - px, cy - py) >= PATCH for _, px, py in chosen):
            chosen.append((drop, cx, cy))
        if len(chosen) >= limit:
            break
    return chosen


def annotate(image, drops, positions, regions, label):
    """Heatmap overlay plus numbered circles on the regions that mattered most."""
    display = image.copy()
    width, height = display.size
    scale = 1000 / width if width < 1000 else (1600 / width if width > 1600 else 1.0)
    if scale != 1.0:
        display = display.resize((round(width * scale), round(height * scale)),
                                 Image.LANCZOS)
    width, height = display.size

    heat = np.zeros((MODEL_SIZE, MODEL_SIZE))
    for row, y in enumerate(positions):
        for col, x in enumerate(positions):
            patch_heat = heat[y:y + PATCH, x:x + PATCH]
            heat[y:y + PATCH, x:x + PATCH] = np.maximum(patch_heat, drops[row, col])
    if heat.max() > 0:
        # Alpha scales with the actual score drop (35+ points = strongest),
        # so a tiny effect never looks like a dramatic hot spot.
        alpha = (np.clip(heat, 0, 0.35) / 0.35 * 95).astype(np.uint8)
        colour = (220, 38, 38) if label == "Fake" else (22, 163, 74)
        overlay = Image.new("RGBA", display.size, colour + (0,))
        overlay.putalpha(Image.fromarray(alpha).resize(display.size, Image.BILINEAR))
        display = Image.alpha_composite(display.convert("RGBA"), overlay).convert("RGB")

    draw = ImageDraw.Draw(display)
    line = max(3, width // 220)
    ring = (220, 38, 38) if label == "Fake" else (22, 163, 74)
    try:
        font = ImageFont.load_default(size=max(18, width // 36))
    except TypeError:
        font = ImageFont.load_default()
    for index, (_, cx, cy) in enumerate(regions, start=1):
        px, py = cx / MODEL_SIZE * width, cy / MODEL_SIZE * height
        radius = 0.085 * width
        box = [px - radius, py - radius, px + radius, py + radius]
        draw.ellipse(box, outline=(255, 255, 255), width=line + 4)
        draw.ellipse(box, outline=ring, width=line)
        badge_r = max(15, width // 40)
        bx, by = px - radius, py - radius
        draw.ellipse([bx - badge_r, by - badge_r, bx + badge_r, by + badge_r],
                     fill=ring, outline=(255, 255, 255), width=2)
        draw.text((bx, by), str(index), fill=(255, 255, 255), font=font, anchor="mm")
    return display


def region_name(cx, cy):
    vertical = "upper" if cy < MODEL_SIZE / 3 else (
        "lower" if cy > 2 * MODEL_SIZE / 3 else "middle")
    horizontal = "left" if cx < MODEL_SIZE / 3 else (
        "right" if cx > 2 * MODEL_SIZE / 3 else "centre")
    if vertical == "middle" and horizontal == "centre":
        return "centre of the note"
    if horizontal == "centre":
        return vertical + "-centre area"
    if vertical == "middle":
        return "middle-" + horizontal + " area"
    return vertical + "-" + horizontal + " area"


def region_feature(cx, cy):
    """What usually sits in this part of a note (position-based, hedged).

    The model cannot identify security features, so this only names the
    kind of printed area the circle covers on a typical note layout; it
    never claims the model checked a watermark or security thread.
    """
    x, y = cx / MODEL_SIZE, cy / MODEL_SIZE
    if x < 0.24 and y < 0.36:
        return "the upper-left print and denomination area"
    if x < 0.26:
        return ("the left-side print area (where watermark and security "
                "print sit on many Indian notes)")
    if x > 0.76 and y < 0.36:
        return "the upper-right denomination numeral area"
    if x > 0.76:
        return "the right-side denomination and print area"
    if 0.36 < x < 0.68 and y > 0.28:
        return "the central portrait and print-pattern area"
    if y < 0.28:
        return "the top border and denomination print area"
    if y > 0.74:
        return "the lower print and serial-number area"
    return "the print pattern and texture in this region"


def scanning_html(data):
    """Animated scanning view shown while the model + explainability run.

    Pure CSS animation over the uploaded note: moving scan line, grid,
    corner brackets, an ANALYSING chip and cycling status steps. The steps
    describe what the app is actually doing - no forensic checks claimed.
    """
    preview = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    preview.thumbnail((900, 900))
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=82)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    template = """
<style>
.fcd-scan{position:relative;border-radius:12px;overflow:hidden;line-height:0;
  box-shadow:0 4px 24px rgba(15,23,42,.25)}
.fcd-scan img{width:100%;display:block;filter:saturate(.9) brightness(.94)}
.fcd-grid{position:absolute;inset:0;background:
  repeating-linear-gradient(0deg,rgba(56,189,248,.22) 0 1px,transparent 1px 40px),
  repeating-linear-gradient(90deg,rgba(56,189,248,.22) 0 1px,transparent 1px 40px)}
.fcd-line{position:absolute;left:0;right:0;height:4px;top:2%;z-index:3;
  background:linear-gradient(90deg,transparent,#38bdf8 15%,#ffffff 50%,#38bdf8 85%,transparent);
  box-shadow:0 0 22px 6px rgba(56,189,248,.9),0 16px 34px rgba(56,189,248,.4);
  animation:fcd-sweep 1.4s ease-in-out infinite alternate}
@keyframes fcd-sweep{from{top:2%}to{top:97%}}
.fcd-corner{position:absolute;width:42px;height:42px;border:4px solid #38bdf8;z-index:2;
  filter:drop-shadow(0 0 6px rgba(56,189,248,.8))}
.fcd-tl{top:10px;left:10px;border-right:0;border-bottom:0;border-radius:10px 0 0 0}
.fcd-tr{top:10px;right:10px;border-left:0;border-bottom:0;border-radius:0 10px 0 0}
.fcd-bl{bottom:10px;left:10px;border-right:0;border-top:0;border-radius:0 0 0 10px}
.fcd-br{bottom:10px;right:10px;border-left:0;border-top:0;border-radius:0 0 10px 0}
.fcd-chip{position:absolute;top:16px;left:50%;transform:translateX(-50%);z-index:4;
  background:rgba(2,32,54,.85);color:#7dd3fc;border:1px solid #38bdf8;
  padding:6px 16px;border-radius:99px;font:700 13px/1.4 system-ui,sans-serif;
  letter-spacing:2.5px;animation:fcd-pulse 1s ease-in-out infinite alternate}
@keyframes fcd-pulse{from{opacity:.65}to{opacity:1}}
.fcd-status{position:relative;height:1.8em;margin-top:16px;text-align:center;
  font-size:1.08rem;font-weight:700;color:#38bdf8}
.fcd-status span{position:absolute;left:0;right:0;opacity:0;
  animation:fcd-step 6.8s linear infinite}
@keyframes fcd-step{0%{opacity:0;transform:translateY(4px)}
  4%{opacity:1;transform:none}22%{opacity:1}26%,100%{opacity:0}}
.fcd-bar{height:6px;border-radius:99px;background:rgba(56,189,248,.2);overflow:hidden}
.fcd-bar i{display:block;height:100%;width:38%;border-radius:99px;background:#38bdf8;
  animation:fcd-slide 1.1s ease-in-out infinite alternate}
@keyframes fcd-slide{from{transform:translateX(-30%)}to{transform:translateX(195%)}}
@media (prefers-reduced-motion:reduce){.fcd-line,.fcd-bar i,.fcd-status span,.fcd-chip{animation:none}
  .fcd-status span:first-child{opacity:1}}
</style>
<div class="fcd-scan">
  <img src="data:image/jpeg;base64,__IMG__" alt="Note being analysed">
  <div class="fcd-grid"></div><div class="fcd-line"></div>
  <div class="fcd-chip">ANALYSING</div>
  <div class="fcd-corner fcd-tl"></div><div class="fcd-corner fcd-tr"></div>
  <div class="fcd-corner fcd-bl"></div><div class="fcd-corner fcd-br"></div>
</div>
<div class="fcd-status">
  <span style="animation-delay:0s">Scanning note image...</span>
  <span style="animation-delay:1.7s">Running the CNN model...</span>
  <span style="animation-delay:3.4s">Mapping regions the model focused on...</span>
  <span style="animation-delay:5.1s">Preparing your result...</span>
</div>
<div class="fcd-bar"><i></i></div>
"""
    return template.replace("__IMG__", encoded)


@st.cache_data(show_spinner=False)
def analyse(data):
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)
    weights = get_weights()
    _, _, probs = predict(buf, weights)
    fake_score = float(probs[0])
    label = "Fake" if fake_score >= 0.5 else "Real"
    confidence = fake_score if label == "Fake" else 1.0 - fake_score
    drops, positions = occlusion_drops(image, weights, label, confidence)
    regions = top_regions(drops, positions)
    total_drop = float(np.clip(drops, 0, None).sum())
    marked = annotate(image, drops, positions, regions, label)
    out = io.BytesIO()
    marked.save(out, format="PNG")
    return label, confidence, out.getvalue(), tuple(regions), total_drop


def percent(value):
    return ">99.9%" if value >= 0.9995 else format(value * 100, ".1f") + "%"


st.title("Fake Currency Detection")
st.caption("Upload a photo of a currency note. You get a clear Real/Fake answer "
           "plus a picture showing which parts of the note the model focused on. "
           "Demo trained on a small learning dataset - not for financial decisions.")

upload = st.file_uploader("Upload a currency note image", type=["png", "jpg", "jpeg"])
sample = st.selectbox("...or try a sample note", ["Choose a sample"] + list(SAMPLES))

data, name = None, None
if upload is not None:
    data, name = upload.getvalue(), upload.name
elif sample in SAMPLES and Path(SAMPLES[sample]).exists():
    data, name = Path(SAMPLES[sample]).read_bytes(), sample

if data is None:
    st.info("Upload a note image, or pick one of the sample notes above to see "
            "the verdict and the circled regions the model focused on.")
else:
    scanning = st.empty()
    scanning.markdown(scanning_html(data), unsafe_allow_html=True)
    time.sleep(0.15)  # let the scanning view reach the browser first
    started = time.time()
    try:
        label, confidence, marked_png, regions, total_drop = analyse(data)
        # Keep the scan clearly visible (~2.8s) even on a cached result.
        remaining = 2.8 - (time.time() - started)
        if remaining > 0:
            time.sleep(remaining)
    except Exception as exc:
        scanning.empty()
        st.error("Prediction failed: " + str(exc))
    else:
        scanning.empty()
        banner = st.success if label == "Real" else st.error
        banner(label + " - " + percent(confidence) + " confidence")

        st.image(marked_png,
                 caption="Numbered circles: the regions that most influenced "
                         "the " + label + " verdict (" + str(name) + ")",
                 use_container_width=True)

        st.subheader("Why this verdict? What each circle means")
        if regions and regions[0][0] > 0:
            direction = ("looked suspicious to the model" if label == "Fake"
                         else "looked genuine to the model")
            for index, (drop, cx, cy) in enumerate(regions, start=1):
                share = (drop / total_drop * 100) if total_drop > 0 else 0.0
                covered_score = max(0.0, confidence - drop)
                st.markdown(
                    "**Circle " + str(index) + " - " + region_name(cx, cy) +
                    "** (covers " + region_feature(cx, cy) + "): the print "
                    "pattern here " + direction + ". When this region was "
                    "hidden from the model, its " + label + " score fell "
                    "from " + percent(confidence) + " to " +
                    percent(covered_score) + " (-" +
                    format(drop * 100, ".1f") + " points, about " +
                    format(share, ".0f") + "% of the total measured "
                    "influence), so this area is part of why the verdict "
                    "is " + label + ".")
            if regions[0][0] < 0.02:
                st.write("Each circled effect is small, so this verdict is "
                         "based on the note as a whole rather than one spot.")
        else:
            st.write("No single region dominated this decision - covering any "
                     "one area barely changed the score, so the verdict is "
                     "based on the note as a whole rather than one spot.")
        st.caption("How to read this: a grey patch was slid over the note and "
                   "the score drop was measured at each position (occlusion "
                   "sensitivity). The circles and shading show the regions the "
                   "model focused on - they are not forensic proof, and the "
                   "model does not check watermarks or security threads "
                   "directly. Always check a note's security features or ask "
                   "a bank if unsure.")

        with st.expander("View the original image"):
            st.image(Image.open(io.BytesIO(data)), use_container_width=True)

st.divider()
st.caption("CNN by Aditya Raj (pure NumPy inference, no TensorFlow). "
           "Validation accuracy ~97.5% on the held-out split of a small "
           "learning dataset. Source: github.com/AdityaRaj2434/FakeCurrencyDetection")
