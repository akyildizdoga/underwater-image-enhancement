"""
plot_results.py

Creates comparison figures from the batch evaluation results.

Input:
    results/batch_all/per_image_results.csv   (created by batch_evaluate.py)

Outputs (in results/figures/):
    mean_metrics.png    -> mean PSNR and SSIM per method (with standard deviation)
    boxplots.png        -> distribution of PSNR and SSIM over all images
    best_counts.png     -> number of images where each method scored highest

Usage:
    python plot_results.py
    python plot_results.py --input results/batch_50/per_image_results.csv
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


METHODS = ["Original", "Gray-World", "CLAHE", "Gamma", "Combined"]

# One fixed color per method, used in every figure
COLORS = {
    "Original": "#9E9E9E",
    "Gray-World": "#E8A33D",
    "CLAHE": "#2E86AB",
    "Gamma": "#C0504D",
    "Combined": "#3BA55C",
}

OUTPUT_DIR = Path("results/figures")


# ---------------------------------------------------------------
# 1. Load results
# ---------------------------------------------------------------
def load_results(csv_path):
    psnr = {m: [] for m in METHODS}
    ssim = {m: [] for m in METHODS}

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for m in METHODS:
                psnr[m].append(float(row[f"{m} PSNR"]))
                ssim[m].append(float(row[f"{m} SSIM"]))

    psnr = {m: np.array(v) for m, v in psnr.items()}
    ssim = {m: np.array(v) for m, v in ssim.items()}
    return psnr, ssim


# ---------------------------------------------------------------
# 2. Figures
# ---------------------------------------------------------------
def plot_mean_metrics(psnr, ssim, n_images, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = [COLORS[m] for m in METHODS]

    for ax, data, title, unit in [
        (axes[0], psnr, "Mean PSNR", "PSNR (dB)"),
        (axes[1], ssim, "Mean SSIM", "SSIM"),
    ]:
        means = [data[m].mean() for m in METHODS]
        stds = [data[m].std() for m in METHODS]
        bars = ax.bar(METHODS, means, yerr=stds, capsize=4,
                      color=colors, edgecolor="black", linewidth=0.6)
        for bar, mean in zip(bars, means):
            label = f"{mean:.2f}" if unit.startswith("PSNR") else f"{mean:.4f}"
            ax.text(bar.get_x() + bar.get_width() / 2, mean / 2, label,
                    ha="center", va="center", fontsize=9,
                    color="white", fontweight="bold")
        ax.set_title(f"{title} (n = {n_images}, error bars = std)")
        ax.set_ylabel(unit)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_boxplots(psnr, ssim, n_images, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for ax, data, title, unit in [
        (axes[0], psnr, "PSNR distribution", "PSNR (dB)"),
        (axes[1], ssim, "SSIM distribution", "SSIM"),
    ]:
        box = ax.boxplot([data[m] for m in METHODS], patch_artist=True,
                         showmeans=True, widths=0.6,
                         meanprops={"marker": "^", "markerfacecolor": "white",
                                    "markeredgecolor": "black"},
                         flierprops={"marker": "o", "markersize": 3,
                                     "alpha": 0.4})
        ax.set_xticks(range(1, len(METHODS) + 1), METHODS)
        for patch, m in zip(box["boxes"], METHODS):
            patch.set_facecolor(COLORS[m])
            patch.set_alpha(0.8)
        ax.set_title(f"{title} (n = {n_images})")
        ax.set_ylabel(unit)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)

    fig.text(0.5, 0.005, "Line = median, triangle = mean, dots = outliers",
             ha="center", fontsize=8, color="dimgray")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_best_counts(psnr, ssim, n_images, output_path):
    psnr_matrix = np.stack([psnr[m] for m in METHODS], axis=1)
    ssim_matrix = np.stack([ssim[m] for m in METHODS], axis=1)
    best_psnr = np.bincount(psnr_matrix.argmax(axis=1), minlength=len(METHODS))
    best_ssim = np.bincount(ssim_matrix.argmax(axis=1), minlength=len(METHODS))

    x = np.arange(len(METHODS))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = [COLORS[m] for m in METHODS]
    b1 = ax.bar(x - width / 2, best_psnr, width, color=colors,
                edgecolor="black", linewidth=0.6, label="Best PSNR")
    b2 = ax.bar(x + width / 2, best_ssim, width, color=colors,
                edgecolor="black", linewidth=0.6, hatch="//", label="Best SSIM")
    ax.bar_label(b1, fontsize=8, padding=2)
    ax.bar_label(b2, fontsize=8, padding=2)
    ax.set_xticks(x, METHODS)
    ax.set_ylabel("Number of images")
    ax.set_title(f"Number of images where each method scored highest (n = {n_images})")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------
# 3. Main
# ---------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Plot batch evaluation results")
    parser.add_argument("--input", default="results/batch_all/per_image_results.csv",
                        help="Path to per_image_results.csv")
    args = parser.parse_args()

    csv_path = Path(args.input)
    if not csv_path.exists():
        raise FileNotFoundError(f"Results file not found: {csv_path}")

    psnr, ssim = load_results(csv_path)
    n_images = len(psnr["Original"])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plot_mean_metrics(psnr, ssim, n_images, OUTPUT_DIR / "mean_metrics.png")
    plot_boxplots(psnr, ssim, n_images, OUTPUT_DIR / "boxplots.png")
    plot_best_counts(psnr, ssim, n_images, OUTPUT_DIR / "best_counts.png")

    # How often does each method improve on the unprocessed image?
    print(f"\nImages evaluated: {n_images}")
    print("\nShare of images where the method beats the Original image:")
    print(f"{'Method':<12}{'PSNR better':>14}{'SSIM better':>14}")
    print("-" * 40)
    for m in METHODS[1:]:
        psnr_better = (psnr[m] > psnr["Original"]).mean() * 100
        ssim_better = (ssim[m] > ssim["Original"]).mean() * 100
        print(f"{m:<12}{psnr_better:>13.1f}%{ssim_better:>13.1f}%")

    print(f"\nFigures saved in: {OUTPUT_DIR}")
    for name in ["mean_metrics.png", "boxplots.png", "best_counts.png"]:
        print(f"  - {OUTPUT_DIR / name}")


if __name__ == "__main__":
    main()