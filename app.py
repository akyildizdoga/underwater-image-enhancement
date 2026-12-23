"""
app.py - User interface for the underwater image enhancement project.

Run:
    streamlit run app.py

Features:
    - Choose an image from the UIEB dataset or upload your own image.
    - See the original image and the four enhancement methods side by side.
    - Change the CLAHE clip limit and the gamma value.
    - For UIEB images: compare every method with the reference image (PSNR, SSIM).
    - See the Gray-World red gain and a warning when it is very high.
    - Download any enhanced image.
    - Browse the results of the full 890-image experiment.
"""

import csv
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

# Same methods as in the experiments
from batch_evaluate import gray_world, apply_clahe, gamma_correction


RAW_DIR = Path("data/raw-890")
REF_DIR = Path("data/reference-890")
SUMMARY_CSV = Path("results/batch_all/summary.csv")
FIGURES_DIR = Path("results/figures")
HIST_DIR = Path("results/histograms")
WORST_DIR = Path("results/worst_cases")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
HIGH_GAIN = 10  # red gain above this value often led to artifacts in our analysis

st.set_page_config(page_title="Underwater Image Enhancement", layout="wide")


# ---------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------
def to_rgb(image_bgr):
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def red_gain(image_bgr):
    """Gray-World gain for the red channel (same formula as gray_world)."""
    img = image_bgr.astype(np.float32)
    channel_means = img.mean(axis=(0, 1))
    scales = channel_means.mean() / np.maximum(channel_means, 1e-6)
    return float(scales[2])  # OpenCV order is B, G, R


def encode_png(image_bgr):
    ok, buffer = cv2.imencode(".png", image_bgr)
    return buffer.tobytes() if ok else None


@st.cache_data
def list_dataset_images():
    if not RAW_DIR.exists():
        return []
    files = [p.name for p in RAW_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
    # Natural sort: 2_img_ before 10_img_
    return sorted(files, key=lambda n: (int(n.split("_")[0]) if n.split("_")[0].isdigit() else 10**9, n))


@st.cache_data
def load_image(path_str):
    return cv2.imread(path_str)


def enhance(original, clip_limit, gamma):
    gw = gray_world(original)
    return {
        "Original": original,
        "Gray-World": gw,
        "CLAHE": apply_clahe(original, clip_limit=clip_limit),
        "Gamma Correction": gamma_correction(original, gamma=gamma),
        "Combined (Gray-World + CLAHE)": apply_clahe(gw, clip_limit=clip_limit),
    }


# ---------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------
st.sidebar.title("Settings")

dataset_images = list_dataset_images()
sources = ["Upload my own image"]
if dataset_images:
    sources.insert(0, "UIEB dataset image")
source = st.sidebar.radio("Image source", sources)

original, reference, image_name = None, None, None

if source == "UIEB dataset image":
    default_index = dataset_images.index("139_img_.png") if "139_img_.png" in dataset_images else 0
    image_name = st.sidebar.selectbox("Choose an image", dataset_images, index=default_index,
                                      help="Tip: 139_img_.png is the case where Combined fails the most. "
                                           "909_img_.png is where Combined works best.")
    original = load_image(str(RAW_DIR / image_name))
    ref_path = REF_DIR / image_name
    reference = load_image(str(ref_path)) if ref_path.exists() else None
else:
    uploaded = st.sidebar.file_uploader("Upload an underwater image", type=["png", "jpg", "jpeg", "bmp"])
    if uploaded is not None:
        data = np.frombuffer(uploaded.read(), dtype=np.uint8)
        original = cv2.imdecode(data, cv2.IMREAD_COLOR)
        image_name = uploaded.name
        if original is None:
            st.sidebar.error("This file could not be read as an image.")

st.sidebar.markdown("---")
st.sidebar.subheader("Method parameters")
clip_limit = st.sidebar.slider("CLAHE clip limit", 0.5, 6.0, 2.0, 0.5,
                               help="Higher values give stronger local contrast. Experiments used 2.0.")
gamma = st.sidebar.slider("Gamma value", 0.2, 2.0, 0.6, 0.05,
                          help="Below 1 brightens the image, above 1 darkens it. Experiments used 0.6.")
if clip_limit != 2.0 or gamma != 0.6:
    st.sidebar.info("Parameters differ from the experiment settings (clip limit 2.0, gamma 0.6).")


# ---------------------------------------------------------------
# Main page
# ---------------------------------------------------------------
st.title("Underwater Image Enhancement")
st.write(
    "Underwater photos often look blue or green and have low contrast, because water absorbs "
    "red light first and scatters light. This app improves underwater images with four classical "
    "image processing methods (no AI) and compares them."
)

tab_try, tab_results, tab_methods = st.tabs(["Try the methods", "Experiment results", "How the methods work"])

# ----- Tab 1: Try the methods -----
with tab_try:
    if original is None:
        st.info("Choose a UIEB image or upload your own image in the sidebar to start.")
    else:
        outputs = enhance(original, clip_limit, gamma)

        # Red gain information
        gain = red_gain(original)
        col_a, col_b = st.columns([1, 3])
        col_a.metric("Gray-World red gain", f"x{gain:.1f}")
        if gain > HIGH_GAIN:
            col_b.warning(
                f"The red channel of this image is almost empty, so Gray-World multiplies it by about "
                f"{gain:.0f}. In our analysis of 890 images, such high gains often caused red speckle "
                f"artifacts, and Combined scored clearly lower than CLAHE alone."
            )
        else:
            col_b.success("The red gain is moderate. Gray-World is not expected to cause strong artifacts here.")

        # Images
        st.subheader(f"Results for {image_name}")
        items = list(outputs.items())
        if reference is not None:
            items.append(("UIEB Reference", reference))
        for row_start in range(0, len(items), 3):
            cols = st.columns(3)
            for col, (title, img) in zip(cols, items[row_start:row_start + 3]):
                col.image(to_rgb(img), caption=title, width="stretch")
                if title not in ("Original", "UIEB Reference"):
                    png = encode_png(img)
                    if png is not None:
                        col.download_button("Download", png,
                                            file_name=f"{Path(image_name).stem}_{title.split(' ')[0].lower()}.png",
                                            mime="image/png", key=f"dl_{title}")

        # Metrics
        if reference is not None:
            if reference.shape != original.shape:
                st.warning("The reference image has a different size, so PSNR and SSIM cannot be computed.")
            else:
                st.subheader("Similarity to the UIEB reference image")
                rows = []
                for title, img in outputs.items():
                    psnr = peak_signal_noise_ratio(reference, img, data_range=255)
                    ssim = structural_similarity(reference, img, channel_axis=2, data_range=255)
                    rows.append({"Method": title, "PSNR (dB)": round(psnr, 2), "SSIM": round(ssim, 4)})
                best_psnr = max(rows, key=lambda r: r["PSNR (dB)"])["Method"]
                best_ssim = max(rows, key=lambda r: r["SSIM"])["Method"]
                st.dataframe(rows, width="stretch", hide_index=True)
                st.write(f"Highest PSNR: **{best_psnr}**  |  Highest SSIM: **{best_ssim}**")
                st.caption(
                    "PSNR measures pixel-level similarity, SSIM measures structural similarity. Higher is "
                    "more similar to the reference. The UIEB references are enhanced target images, not "
                    "physical ground truth, so the scores do not fully describe visual quality."
                )
        else:
            st.caption("No reference image is available for this image, so PSNR and SSIM are not shown.")

# ----- Tab 2: Experiment results -----
with tab_results:
    st.subheader("Results on 890 UIEB images")
    if SUMMARY_CSV.exists():
        with open(SUMMARY_CSV, newline="", encoding="utf-8") as f:
            summary = list(csv.DictReader(f))
        st.dataframe(summary, width="stretch", hide_index=True)
    else:
        st.info("Run `python batch_evaluate.py --limit 0` to create the experiment results.")

    for title, path in [
        ("Mean PSNR and SSIM", FIGURES_DIR / "mean_metrics.png"),
        ("Distribution of the scores", FIGURES_DIR / "boxplots.png"),
        ("Number of images where each method scored highest", FIGURES_DIR / "best_counts.png"),
    ]:
        if path.exists():
            st.markdown(f"**{title}**")
            st.image(str(path), width="stretch")

    st.subheader("Why does Combined sometimes fail?")
    st.write(
        "When the red channel of an underwater image is almost empty, Gray-World multiplies it by a "
        "very large gain. Only a few red levels exist, so the result has a few widely spaced red levels "
        "and some saturated pixels, which appear as red speckles. CLAHE then makes them more visible. "
        "The largest drops occurred for images with a red gain above x10."
    )
    for title, path in [
        ("Worst case: 139_img_.png", WORST_DIR / "139_img_.png"),
        ("RGB histograms of the worst case", HIST_DIR / "139_img__hist.png"),
        ("Red gain vs. SSIM drop (all 890 images)", HIST_DIR / "red_gain_vs_ssim_drop.png"),
    ]:
        if path.exists():
            st.markdown(f"**{title}**")
            st.image(str(path), width="stretch")

# ----- Tab 3: How the methods work -----
with tab_methods:
    st.markdown("""
**1. Gray-World White Balance** - Assumes that the average color of a scene should be gray. It scales the
red, green and blue channels so that their averages become equal. This reduces the blue-green color cast.

**2. CLAHE (Contrast Limited Adaptive Histogram Equalization)** - Improves contrast in small regions of the
image instead of the whole image at once. It is applied only to the brightness (L) channel in LAB color
space, so the colors stay the same. The clip limit prevents too much contrast and noise.

**3. Gamma Correction** - Changes brightness with a power curve. A gamma below 1 brightens dark areas more
than bright areas.

**4. Combined** - Gray-World first (color), then CLAHE (contrast).

**Evaluation** - Each result is compared with the UIEB reference image using PSNR (pixel-level similarity)
and SSIM (structural similarity).
""")