"""
batch_evaluate.py

Runs all enhancement methods on many UIEB images at once and compares
each result with its UIEB reference image using PSNR and SSIM.

Methods (same settings as the single-image scripts):
    - Original     : raw image, no processing (baseline)
    - Gray-World   : Gray-World White Balance
    - CLAHE        : CLAHE on the LAB L channel (clipLimit=2.0, tile 8x8)
    - Gamma        : Gamma Correction (gamma = 0.6)
    - Combined     : Gray-World White Balance + CLAHE

Usage:
    python batch_evaluate.py            -> first 50 images (quick test)
    python batch_evaluate.py --limit 0  -> all 890 images

Outputs (results/batch_50/ for the default test, results/batch_all/ for --limit 0):
    per_image_results.csv  -> PSNR and SSIM of every method for every image
    summary.csv            -> average PSNR / SSIM and "best method" counts
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


# ---------------------------------------------------------------
# 1. Paths
# ---------------------------------------------------------------
RAW_DIR = Path("data/raw-890")
REF_DIR = Path("data/reference-890")

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


# ---------------------------------------------------------------
# 2. Enhancement methods
# ---------------------------------------------------------------
def gray_world(image):
    """Gray-World White Balance: equalize the mean of the B, G, R channels."""
    img = image.astype(np.float32)
    channel_means = img.mean(axis=(0, 1))
    gray_mean = channel_means.mean()
    scales = gray_mean / np.maximum(channel_means, 1e-6)
    balanced = img * scales
    return np.clip(balanced, 0, 255).astype(np.uint8)


def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """CLAHE applied only to the lightness (L) channel in LAB color space."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced_l = clahe.apply(l)
    enhanced_lab = cv2.merge((enhanced_l, a, b))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def gamma_correction(image, gamma=0.6):
    """Gamma Correction with a lookup table (gamma < 1 brightens dark areas)."""
    table = np.array([
        ((i / 255.0) ** gamma) * 255
        for i in range(256)
    ]).astype(np.uint8)
    return cv2.LUT(image, table)


def combined(image):
    """Gray-World White Balance followed by CLAHE."""
    return apply_clahe(gray_world(image))


METHODS = {
    "Original": lambda img: img,
    "Gray-World": gray_world,
    "CLAHE": apply_clahe,
    "Gamma": gamma_correction,
    "Combined": combined,
}


# ---------------------------------------------------------------
# 3. Metrics
# ---------------------------------------------------------------
def compute_metrics(image, reference):
    psnr = peak_signal_noise_ratio(reference, image, data_range=255)
    ssim = structural_similarity(reference, image, channel_axis=2, data_range=255)
    return psnr, ssim


# ---------------------------------------------------------------
# 4. Main
# ---------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Batch evaluation on UIEB images")
    parser.add_argument(
        "--limit", type=int, default=50,
        help="Number of images to process (0 = all images). Default: 50",
    )
    args = parser.parse_args()

    if not RAW_DIR.exists() or not REF_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folders not found. Expected: {RAW_DIR} and {REF_DIR}"
        )

    raw_files = sorted(
        p for p in RAW_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if args.limit > 0:
        raw_files = raw_files[:args.limit]

    # Separate folders so the full run does not overwrite the pilot test
    folder_name = "batch_all" if args.limit == 0 else f"batch_{args.limit}"
    OUTPUT_DIR = Path("results") / folder_name
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    skipped = []
    resized = []

    print(f"Processing {len(raw_files)} images...\n")

    for index, raw_path in enumerate(raw_files, start=1):
        ref_path = REF_DIR / raw_path.name
        original = cv2.imread(str(raw_path))
        reference = cv2.imread(str(ref_path))

        if original is None or reference is None:
            skipped.append(raw_path.name)
            continue

        if original.shape != reference.shape:
            # Safety check: metrics need images of the same size
            resized.append(raw_path.name)
            original = cv2.resize(
                original, (reference.shape[1], reference.shape[0]),
                interpolation=cv2.INTER_AREA,
            )

        row = {"image": raw_path.name}
        for method_name, method in METHODS.items():
            enhanced = method(original)
            psnr, ssim = compute_metrics(enhanced, reference)
            row[f"{method_name} PSNR"] = round(psnr, 4)
            row[f"{method_name} SSIM"] = round(ssim, 4)
        rows.append(row)

        if index % 10 == 0 or index == len(raw_files):
            print(f"  {index}/{len(raw_files)} images done")

    if not rows:
        print("No images could be evaluated.")
        return

    # --- Save per-image results ---
    per_image_path = OUTPUT_DIR / "per_image_results.csv"
    with open(per_image_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # --- Summary: averages and how often each method was best ---
    best_psnr_count = {m: 0 for m in METHODS}
    best_ssim_count = {m: 0 for m in METHODS}
    for row in rows:
        best_psnr = max(METHODS, key=lambda m: row[f"{m} PSNR"])
        best_ssim = max(METHODS, key=lambda m: row[f"{m} SSIM"])
        best_psnr_count[best_psnr] += 1
        best_ssim_count[best_ssim] += 1

    summary = []
    for method_name in METHODS:
        psnr_values = [r[f"{method_name} PSNR"] for r in rows]
        ssim_values = [r[f"{method_name} SSIM"] for r in rows]
        summary.append({
            "Method": method_name,
            "Mean PSNR (dB)": round(float(np.mean(psnr_values)), 2),
            "Std PSNR": round(float(np.std(psnr_values)), 2),
            "Mean SSIM": round(float(np.mean(ssim_values)), 4),
            "Std SSIM": round(float(np.std(ssim_values)), 4),
            "Best PSNR count": best_psnr_count[method_name],
            "Best SSIM count": best_ssim_count[method_name],
        })

    summary_path = OUTPUT_DIR / "summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    # --- Print summary table ---
    print(f"\nEvaluated images: {len(rows)}")
    if skipped:
        print(f"Skipped (missing or unreadable): {len(skipped)} -> {skipped[:5]}")
    print(f"Resized to match reference: {len(resized)}")
    if resized:
        resized_path = OUTPUT_DIR / "resized_images.txt"
        resized_path.write_text("\n".join(resized), encoding="utf-8")
        print(f"Resized image list saved: {resized_path}")

    print()
    header = f"{'Method':<12}{'Mean PSNR':>11}{'Mean SSIM':>11}{'Best PSNR':>11}{'Best SSIM':>11}"
    print(header)
    print("-" * len(header))
    for s in summary:
        print(
            f"{s['Method']:<12}"
            f"{s['Mean PSNR (dB)']:>11.2f}"
            f"{s['Mean SSIM']:>11.4f}"
            f"{s['Best PSNR count']:>11}"
            f"{s['Best SSIM count']:>11}"
        )

    print(f"\nSaved: {per_image_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()