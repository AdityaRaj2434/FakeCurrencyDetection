"""Fake Currency Detection - Streamlit demo using the existing CNN in predict.py.

Explainability: the model is a pure-NumPy CNN (no TensorFlow), so Grad-CAM is
not available. Instead we use occlusion sensitivity: a grey patch is slid
over the note (in the model's 64x64 input space) and we measure how much the
Real/Fake score drops when each region is covered. The regions whose removal
hurts the score most are circled on the note, and every circle gets a
matching plain-language explanation below the image. Blank margins are
cropped first so circles land on the note, not the padding. Supports one
side, or both sides (front + back) with a combined verdict. AI estimate -
not forensic proof, not a substitute for bank/RBI verification.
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
DISCLAIMER = ("AI estimate, not a substitute for bank/RBI verification. "
              "Always check a note's security features or ask a bank if unsure.")

st.set_page_config(page_title="Fake Currency Detection", layout="centered")

# --- Minimal glassmorphism theme (presentation only; logic unchanged) ---
GLASS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
.stApp{color:#eef6f3;font-family:'Inter',system-ui,sans-serif;background:radial-gradient(900px 520px at 88% -12%,rgba(245,158,11,.20),transparent 60%),radial-gradient(820px 620px at -12% 18%,rgba(45,212,191,.22),transparent 55%),linear-gradient(160deg,#06231f 0%,#0a2e2a 48%,#101820 100%);background-attachment:fixed}
[data-testid='stHeader']{background:transparent}
[data-testid='stToolbar'],[data-testid='stDecoration'],footer,#MainMenu{display:none!important}
.block-container{max-width:860px;padding:3.4rem 1.25rem 4rem}
.fcd-hero,.stApp [data-testid='stRadio'],.stApp [data-testid='stFileUploader'],.stApp [data-testid='stSelectbox'],.stApp [data-testid='stAlert'],.stApp [data-testid='stImage']{background:rgba(255,255,255,.075);-webkit-backdrop-filter:blur(18px) saturate(145%);backdrop-filter:blur(18px) saturate(145%);border:1px solid rgba(255,255,255,.16);border-radius:22px;box-shadow:0 18px 45px rgba(2,18,16,.32),inset 0 1px 0 rgba(255,255,255,.14)}
.fcd-hero{padding:2.3rem 2.4rem;margin-bottom:1.4rem}
.fcd-eyebrow{display:inline-block;padding:.34rem .8rem;border-radius:999px;border:1px solid rgba(45,212,191,.45);background:rgba(45,212,191,.12);color:#99f6e4;font-size:.72rem;font-weight:700;letter-spacing:.16em;text-transform:uppercase}
.fcd-hero h1{margin:.9rem 0 .55rem;font-size:clamp(2.15rem,6vw,3.3rem);line-height:1.05;font-weight:800;letter-spacing:-.03em;color:#fff}
.fcd-hero p{margin:0;max-width:34rem;color:rgba(238,246,243,.78);font-size:1.05rem;line-height:1.65}
.fcd-hero .fcd-amber{color:#fbbf24}
.stApp [data-testid='stRadio'],.stApp [data-testid='stFileUploader'],.stApp [data-testid='stSelectbox']{padding:1.15rem 1.3rem}
.stApp [data-testid='stWidgetLabel'] p{color:#eef6f3;font-weight:600;font-size:.98rem}
.stApp [data-testid='stRadio'] div[role='radiogroup']{gap:.65rem;flex-wrap:wrap}
.stApp [data-testid='stRadio'] div[role='radiogroup'] label{background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.16);border-radius:999px;padding:.55rem 1rem;cursor:pointer;transition:background .18s,border-color .18s}
.stApp [data-testid='stRadio'] div[role='radiogroup'] label:has(input:checked){background:rgba(45,212,191,.18);border-color:rgba(45,212,191,.6)}
.stApp section[data-testid='stFileUploaderDropzone']{background:rgba(255,255,255,.04);border:1px dashed rgba(255,255,255,.3);border-radius:16px;padding:1rem}
.stApp section[data-testid='stFileUploaderDropzone'] button{background:rgba(45,212,191,.16);border:1px solid rgba(45,212,191,.5);color:#eafffa;border-radius:999px;font-weight:600}
.stApp section[data-testid='stFileUploaderDropzone'] button:hover{background:rgba(45,212,191,.28);color:#fff}
.stApp [data-baseweb='select']>div{background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.18);border-radius:14px;min-height:3rem;color:#eef6f3}
div[data-baseweb='popover'] ul{background:#0d2b27;color:#eef6f3}
.stApp [data-testid='stAlert']{padding:0;overflow:hidden}
.stApp [data-testid='stAlert']>div{background:rgba(255,255,255,.05);border:none;color:#eef6f3;padding:1rem 1.25rem}
.stApp [data-testid='stAlert'] p{font-size:1rem;line-height:1.55}
.stApp [data-testid='stImage']{padding:.65rem}
.stApp [data-testid='stImage'] img{border-radius:15px}
.stApp h2,.stApp h3{color:#fff;letter-spacing:-.02em}
.stApp [data-testid='stMarkdownContainer'] p{line-height:1.7}
.stApp [data-testid='stCaptionContainer'],.stApp [data-testid='stCaptionContainer'] p{color:rgba(238,246,243,.64);line-height:1.65}
.stApp hr{border-color:rgba(255,255,255,.14)}
.stApp [data-testid='stElementContainer']:has(>[data-testid='stRadio']){width:100%}
.stApp [data-testid='stRadio']{width:100%;box-sizing:border-box}
.stApp [data-testid='stRadio'] div[role='radiogroup'] label{flex:0 1 auto}
.stApp [data-testid='stSelectbox'] div[data-baseweb='select']>div{background:rgba(255,255,255,.08)!important;border-color:rgba(255,255,255,.2)!important}
.stApp [data-testid='stSelectbox'] input{color:#eef6f3!important}
div[data-baseweb='popover']>div,div[data-baseweb='popover'] ul{background:#0c2a26!important;color:#eef6f3!important;border:1px solid rgba(255,255,255,.16);border-radius:14px}
div[data-baseweb='popover'] li:hover{background:rgba(45,212,191,.16)!important}
.stApp [data-testid='stSelectbox'] div[data-baseweb='select'],.stApp [data-testid='stSelectbox'] div[data-baseweb='select'] *{background-color:transparent!important}
.stApp [data-testid='stSelectbox'] svg{fill:#99f6e4}
.stApp :focus-visible{outline:2px solid rgba(45,212,191,.8);outline-offset:2px}
@media(max-width:640px){.block-container{padding:1.7rem 1rem 3rem}.fcd-hero{padding:1.5rem 1.35rem}.stApp [data-testid='stRadio'],.stApp [data-testid='stFileUploader'],.stApp [data-testid='stSelectbox']{padding:.95rem 1rem}.stApp [data-testid='stRadio'] div[role='radiogroup'] label{width:100%}}
</style>
"""
st.markdown(GLASS_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_weights():
    return load_weights()


def prepare_image(raw):
    """Orient the photo and crop blank margins so analysis uses the note.

    Without this, white padding around a note is fed to the model and
    occlusion circles can land on the blank margin instead of the note.
    The same prepared image is used for prediction, the heatmap, the
    circles and the display, so coordinates always align.
    """
    image = ImageOps.exif_transpose(raw).convert("RGB")
    arr = np.asarray(image).astype(np.int16)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    background = np.median(border, axis=0)
    mask = np.abs(arr - background).max(axis=2) > 22
    if 0.03 < mask.mean() < 0.98:
        rows = np.where(mask.any(axis=1))[0]
        cols = np.where(mask.any(axis=0))[0]
        pad_y = max(2, int(image.height * 0.015))
        pad_x = max(2, int(image.width * 0.015))
        box = (max(0, cols[0] - pad_x), max(0, rows[0] - pad_y),
               min(image.width, cols[-1] + pad_x + 1),
               min(image.height, rows[-1] + pad_y + 1))
        if (box[2] - box[0]) * (box[3] - box[1]) < 0.97 * image.width * image.height:
            image = image.crop(box)
    if image.height > image.width * 1.1:
        # Notes are landscape; turn portrait photos sideways to match.
        image = image.rotate(-90, expand=True)
    return image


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

    Pure CSS animation over the cropped note: moving scan line, grid,
    corner brackets, an ANALYSING chip and cycling status steps. The steps
    describe what the app is actually doing - no forensic checks claimed.
    """
    preview = prepare_image(Image.open(io.BytesIO(data)))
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
  repeating-linear-gradient(0deg,rgba(45,212,191,.22) 0 1px,transparent 1px 40px),
  repeating-linear-gradient(90deg,rgba(45,212,191,.22) 0 1px,transparent 1px 40px)}
.fcd-line{position:absolute;left:0;right:0;height:4px;top:2%;z-index:3;
  background:linear-gradient(90deg,transparent,#2dd4bf 15%,#ffffff 50%,#2dd4bf 85%,transparent);
  box-shadow:0 0 22px 6px rgba(45,212,191,.9),0 16px 34px rgba(45,212,191,.4);
  animation:fcd-sweep 1.4s ease-in-out infinite alternate}
@keyframes fcd-sweep{from{top:2%}to{top:97%}}
.fcd-corner{position:absolute;width:42px;height:42px;border:4px solid #2dd4bf;z-index:2;
  filter:drop-shadow(0 0 6px rgba(45,212,191,.8))}
.fcd-tl{top:10px;left:10px;border-right:0;border-bottom:0;border-radius:10px 0 0 0}
.fcd-tr{top:10px;right:10px;border-left:0;border-bottom:0;border-radius:0 10px 0 0}
.fcd-bl{bottom:10px;left:10px;border-right:0;border-top:0;border-radius:0 0 0 10px}
.fcd-br{bottom:10px;right:10px;border-left:0;border-top:0;border-radius:0 0 10px 0}
.fcd-chip{position:absolute;top:16px;left:50%;transform:translateX(-50%);z-index:4;
  background:rgba(2,32,54,.85);color:#99f6e4;border:1px solid #2dd4bf;
  padding:6px 16px;border-radius:99px;font:700 13px/1.4 system-ui,sans-serif;
  letter-spacing:2.5px;animation:fcd-pulse 1s ease-in-out infinite alternate}
@keyframes fcd-pulse{from{opacity:.65}to{opacity:1}}
.fcd-status{position:relative;height:1.8em;margin-top:16px;text-align:center;
  font-size:1.08rem;font-weight:700;color:#2dd4bf}
.fcd-status span{position:absolute;left:0;right:0;opacity:0;
  animation:fcd-step 6.8s linear infinite}
@keyframes fcd-step{0%{opacity:0;transform:translateY(4px)}
  4%{opacity:1;transform:none}22%{opacity:1}26%,100%{opacity:0}}
.fcd-bar{height:6px;border-radius:99px;background:rgba(45,212,191,.2);overflow:hidden}
.fcd-bar i{display:block;height:100%;width:38%;border-radius:99px;background:#2dd4bf;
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
    image = prepare_image(Image.open(io.BytesIO(data)))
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


def points(value):
    return format(value * 100, ".2f" if abs(value) < 0.001 else ".1f")


def fake_score_of(result):
    label, confidence = result[0], result[1]
    return confidence if label == "Fake" else 1.0 - confidence


def scan_and_analyse(data):
    """Show the scanning animation for ~2.8s while the analysis runs."""
    scanning = st.empty()
    scanning.markdown(scanning_html(data), unsafe_allow_html=True)
    time.sleep(0.15)  # let the scanning view reach the browser first
    started = time.time()
    try:
        result = analyse(data)
        remaining = 2.8 - (time.time() - started)
        if remaining > 0:
            time.sleep(remaining)
    finally:
        scanning.empty()
    return result


def show_side(title, name, result):
    """Circled image plus a matching explanation for every circle."""
    label, confidence, marked_png, regions, total_drop = result
    st.subheader(title + ": " + label + " - " + percent(confidence) + " confidence")
    st.image(marked_png,
             caption="Numbered circles on the note: the regions that most "
                     "influenced the " + label + " verdict (" + str(name) + ")",
             use_container_width=True)
    st.markdown("**Why this verdict? What each circle means**")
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
                percent(covered_score) + " (-" + points(drop) +
                " points, about " + format(share, ".0f") + "% of the "
                "total measured influence), so this area is part of why "
                "the verdict is " + label + ".")
        if regions[0][0] < 0.02:
            st.write("Each circled effect is small, so this verdict is "
                     "based on the note as a whole rather than one spot.")
    else:
        st.write("No single region dominated this decision - covering any "
                 "one area barely changed the score, so the verdict is "
                 "based on the note as a whole rather than one spot.")


def pick_image(key, label):
    upload = st.file_uploader(label + " image", type=["png", "jpg", "jpeg"],
                              key=key + "_upload")
    sample = st.selectbox("...or try a sample for " + label.lower(),
                          ["Choose a sample"] + list(SAMPLES),
                          key=key + "_sample")
    if upload is not None:
        return upload.getvalue(), upload.name
    if sample in SAMPLES and Path(SAMPLES[sample]).exists():
        return Path(SAMPLES[sample]).read_bytes(), sample
    return None, None


st.markdown("""<div class='fcd-hero'><span class='fcd-eyebrow'>CNN &middot; Explainable</span><h1>Fake Currency<br>Detection<span class='fcd-amber'>.</span></h1><p>Upload a note. Get a clear Real / Fake verdict &mdash; and see which parts of the note the model focused on.</p></div>""", unsafe_allow_html=True)
st.caption("Tip: keep the note upright and filling the frame. Margins are auto-cropped; portrait photos are rotated. Demo trained on a small learning dataset.")

mode = st.radio("How do you want to check the note?",
                ["Check one side", "Check both sides (front + back)"],
                horizontal=True)

if mode == "Check one side":
    data, name = pick_image("single", "Upload a currency note")
    if data is None:
        st.info("Upload a note image, or pick a sample note above. "
                "Checking one side is a partial check - for a fuller "
                "check, use both-sides mode.")
    else:
        try:
            result = scan_and_analyse(data)
        except Exception as exc:
            st.error("Prediction failed: " + str(exc))
        else:
            banner = st.success if result[0] == "Real" else st.error
            banner(result[0] + " - " + percent(result[1]) + " confidence")
            st.info("One side only: this is a partial check. Checking both "
                    "the front and back gives a fuller picture.")
            show_side("Result", name, result)
            st.warning(DISCLAIMER)
else:
    front_data, front_name = pick_image("front", "Front of the note")
    back_data, back_name = pick_image("back", "Back of the note")
    if front_data is None or back_data is None:
        st.info("Add both the front and back of the note (upload or pick "
                "a sample for each side) to get a combined verdict.")
    else:
        try:
            front_result = scan_and_analyse(front_data)
            back_result = scan_and_analyse(back_data)
        except Exception as exc:
            st.error("Prediction failed: " + str(exc))
        else:
            combined_fake = (0.5 * (fake_score_of(front_result) + fake_score_of(back_result)) / 2 + 0.5 * max(fake_score_of(front_result), fake_score_of(back_result)))  # suspicious side weighted more
                             # suspicious side weighted more heavily
            final_label = "Fake" if combined_fake >= 0.5 else "Real"
            final_confidence = (combined_fake if final_label == "Fake"
                                else 1.0 - combined_fake)
            banner = st.success if final_label == "Real" else st.error
            banner("Final verdict (both sides): " + final_label + " - " +
                   percent(final_confidence) + " confidence")
            st.write("Combined score: the front scored " +
                     percent(fake_score_of(front_result)) + " Fake and the "
                     "back scored " + percent(fake_score_of(back_result)) +
                     " Fake, combining (more suspicious side weighted more) to " + percent(combined_fake) +
                     " Fake overall, so the combined verdict is " +
                     final_label + ".")
            st.warning(DISCLAIMER)
            show_side("Front", front_name, front_result)
            show_side("Back", back_name, back_result)

st.divider()
st.caption("How to read the circles: a grey patch was slid over the cropped "
           "note and the score drop was measured at each position (occlusion "
           "sensitivity). The circles and shading show the regions the model "
           "focused on - they are not forensic proof, and the model does "
           "not check watermarks or security threads directly.")
st.caption("CNN by Aditya Raj (pure NumPy inference, no TensorFlow). "
           "Validation accuracy ~97.5% on the held-out split of a small "
           "learning dataset. Source: github.com/AdityaRaj2434/FakeCurrencyDetection")
