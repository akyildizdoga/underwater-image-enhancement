"""
analyze_histograms.py

Tests the hypothesis from the worst-case analysis:
    "When the red channel of an image is almost empty, Gray-World applies a
     very large gain to it, which turns noise into red artifacts. CLAHE then
     makes these artifacts stronger, so Combined scores much lower than CLAHE."

Two analyses:
    1. RGB histograms of the worst cases (and one control image where Combined
       beats CLAHE the most), for Original, Gray-World, CLAHE, Combined and
       Reference.
    2. For all 890 images: the Gray-World red gain vs. the SSIM drop
       (CLAHE SSIM - Combined SSIM), with a rank (Spearman) correlation.

Input:
    results/batch_all/per_image_results.csv
    results/worst_cases/worst_cases.csv
    data/raw-890/ and data/reference-890/

Outputs (in results/histograms/):
    <image name>_hist.png           -> RGB histograms of one image
    red_gain_vs_ssim_drop.png       -> scatter plot over all images
    red_gain.csv                    -> red gain and SSIM drop of every image

Usage:
    python analyze_histograms.py
"""

import csv
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

# Use exactly the same methods as the batch evaluation
from batch_evaluate import gray_world, apply_clahe, combined


RAW_DIR = Path("data/raw-890")
REF_DIR = Path("data/reference-890")
BATCH_CSV = Path("results/batch_all/per_image_results.csv")
WORST_CSV = Path("results/worst_cases/worst_cases.csv")
OUTPUT_DIR = Path("results/histograms")

CHANNEL_COLORS = {"R": "red", "G": "green", "B": "blue"}


def red_gain(image_bgr):
    """Gray-World gain applied to the red channel.

    Same steps as gray_world() in batch_evaluate.py:
        channel_means = img.mean(axis=(0, 1))
        gray_mean = channel_means.mean()
        scales = gray_mean / np.maximum(channel_means, 1e-6)
    OpenCV stores channels as B, G, R, so the red scale is scales[2].
    """
    img = image_bgr.astype(np.float32)
    channel_means = img.mean(axis=(0, 1))
    gray_mean = channel_means.mean()
    scales = gray_mean / np.maximum(channel_means, 1e-6)
    return float(scales[2])


def red_stats(original, gw):
    """% of red pixels that are 0 in the original, and 255 after Gray-World."""
    zero = (original[:, :, 2] == 0).mean() * 100
    saturated = (gw[:, :, 2] == 255).mean() * 100
    return zero, saturated


# ---------------------------------------------------------------
# 1. Histograms of selected images
# ---------------------------------------------------------------
def plot_histograms(name, label):
    original = cv2.imread(str(RAW_DIR / name))
    reference = cv2.imread(str(REF_DIR / name))
    if original is None or reference is None:
        print(f"{name}: could not be loaded, skipped")
        return

    gw = gray_world(original)
    outputs = {
        "Original": original,
        "Gray-World": gw,
        "CLAHE": apply_clahe(original),
        "Combined": combined(original),
        "Reference": reference,
    }

    fig, axes = plt.subplots(2, 5, figsize=(22, 7.5),
                             gridspec_kw={"height_ratios": [1, 1.1]})
    for col, (title, img) in enumerate(outputs.items()):
        axes[0, col].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[0, col].set_title(title, fontsize=11)
        axes[0, col].axis("off")

        ax = axes[1, col]
        for idx, ch in zip((2, 1, 0), ("R", "G", "B")):  # OpenCV order is B, G, R
            hist = cv2.calcHist([img], [idx], None, [256], [0, 256]).ravel()
            ax.plot(hist, color=CHANNEL_COLORS[ch], linewidth=1, label=ch)
        ax.set_yscale("log")
        ax.set_xlim(0, 255)
        ax.set_xlabel("Pixel value")
        if col == 0:
            ax.set_ylabel("Pixel count (log scale)")
            ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

    zero, saturated = red_stats(original, gw)
    fig.suptitle(
        f"{name} ({label})  |  Gray-World red gain: x{red_gain(original):.1f}  |  "
        f"red = 0 in Original: {zero:.1f}%  |  red = 255 after Gray-World: {saturated:.1f}%",
        fontsize=12)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"{Path(name).stem}_hist.png", dpi=110)
    plt.close(fig)

    print(f"{name:<16}{label:<10}{red_gain(original):>10.1f}{zero:>12.1f}%{saturated:>14.1f}%")


# ---------------------------------------------------------------
# 2. Red gain vs. SSIM drop over all images
# ---------------------------------------------------------------
def gain_vs_drop(rows):
    names, gains, drops = [], [], []
    for i, row in enumerate(rows, start=1):
        img = cv2.imread(str(RAW_DIR / row["image"]))
        if img is None:
            continue
        names.append(row["image"])
        gains.append(red_gain(img))
        drops.append(float(row["CLAHE SSIM"]) - float(row["Combined SSIM"]))
        if i % 100 == 0:
            print(f"  {i}/{len(rows)} images read")

    gains, drops = np.array(gains), np.array(drops)
    # scipy handles tied values correctly (average ranks) and gives a p-value
    rho, p_value = spearmanr(gains, drops)

    with open(OUTPUT_DIR / "red_gain.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "Gray-World red gain", "SSIM drop (CLAHE - Combined)"])
        for n, g, d in zip(names, gains, drops):
            writer.writerow([n, round(g, 3), round(d, 4)])

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(gains, drops, s=10, alpha=0.5, color="#2E86AB")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Gray-World red gain (log scale)")
    ax.set_ylabel("SSIM drop (CLAHE - Combined)")
    ax.set_title(f"Red gain vs. SSIM drop (n = {len(gains)}, Spearman rho = {rho:.2f})")
    ax.text(0.01, 0.97, "Above 0: Combined worse than CLAHE\nBelow 0: Combined better than CLAHE",
            transform=ax.transAxes, va="top", fontsize=9, color="dimgray")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "red_gain_vs_ssim_drop.png", dpi=150)
    plt.close(fig)

    # Average SSIM drop by red-gain group
    print(f"\nSpearman rank correlation (red gain vs. SSIM drop): "
          f"rho = {rho:.3f}, p = {p_value:.2e}")
    print("\nAverage SSIM drop by Gray-World red gain:")
    print(f"{'Red gain':<14}{'Images':>8}{'Mean drop':>12}")
    print("-" * 34)
    for low, high in [(0, 1.5), (1.5, 3), (3, 10), (10, np.inf)]:
        mask = (gains >= low) & (gains < high)
        label = f"x{low:g} - x{high:g}" if np.isfinite(high) else f"x{low:g}+"
        mean = f"{drops[mask].mean():>12.4f}" if mask.any() else f"{'-':>12}"
        print(f"{label:<14}{mask.sum():>8}{mean}")


# ---------------------------------------------------------------
# 3. Main
# ---------------------------------------------------------------
def main():
    for path in (BATCH_CSV, WORST_CSV):
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(BATCH_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(WORST_CSV, newline="", encoding="utf-8") as f:
        worst_names = [r["image"] for r in csv.DictReader(f)]

    # Control image: where Combined beats CLAHE the most
    control = max(rows, key=lambda r: float(r["Combined SSIM"]) - float(r["CLAHE SSIM"]))

    print("\nRGB histograms:\n")
    print(f"{'Image':<16}{'Type':<10}{'Red gain':>10}{'Red=0 (Orig)':>13}{'Red=255 (GW)':>15}")
    print("-" * 64)
    for name in worst_names:
        plot_histograms(name, "worst")
    plot_histograms(control["image"], "control")

    print("\nReading all images for red gain analysis...")
    gain_vs_drop(rows)

    print(f"\nFigures and table saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()