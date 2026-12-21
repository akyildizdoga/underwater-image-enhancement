"""
inspect_worst_cases.py

Finds the images where Combined (Gray-World + CLAHE) scores much lower
than CLAHE alone, and saves a side-by-side comparison for each one.

Why compare Combined with CLAHE?
    Combined = Gray-World + CLAHE. The only difference between the two
    methods is the Gray-World step. So the images where Combined is much
    worse than CLAHE show what the Gray-World step does wrong.

Input:
    results/batch_all/per_image_results.csv   (created by batch_evaluate.py)
    data/raw-890/ and data/reference-890/

Outputs (in results/worst_cases/):
    <image name>.png         -> Original | Gray-World | CLAHE | Combined | Reference
    worst_cases.csv          -> scores and mean R, G, B values of each case

Usage:
    python inspect_worst_cases.py            -> 6 worst cases
    python inspect_worst_cases.py --top 10   -> 10 worst cases
"""

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt

# Use exactly the same methods as the batch evaluation
from batch_evaluate import gray_world, apply_clahe, combined


RAW_DIR = Path("data/raw-890")
REF_DIR = Path("data/reference-890")
INPUT_CSV = Path("results/batch_all/per_image_results.csv")
OUTPUT_DIR = Path("results/worst_cases")


def mean_rgb(image_bgr):
    """Mean value of the R, G and B channels (0-255)."""
    b, g, r = image_bgr.reshape(-1, 3).mean(axis=0)
    return r, g, b


def main():
    parser = argparse.ArgumentParser(description="Inspect worst Combined cases")
    parser.add_argument("--top", type=int, default=6,
                        help="Number of cases to inspect. Default: 6")
    args = parser.parse_args()

    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Results file not found: {INPUT_CSV}")

    # 1. Read results and rank by SSIM drop: CLAHE SSIM - Combined SSIM
    with open(INPUT_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        row["ssim_drop"] = float(row["CLAHE SSIM"]) - float(row["Combined SSIM"])

    worst = sorted(rows, key=lambda r: r["ssim_drop"], reverse=True)[:args.top]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []

    print(f"\nTop {len(worst)} images where Combined is worse than CLAHE (by SSIM):\n")
    print(f"{'Image':<16}{'CLAHE SSIM':>12}{'Comb. SSIM':>12}{'Drop':>8}")
    print("-" * 48)

    for row in worst:
        name = row["image"]
        original = cv2.imread(str(RAW_DIR / name))
        reference = cv2.imread(str(REF_DIR / name))
        if original is None or reference is None:
            print(f"{name:<16} could not be loaded, skipped")
            continue

        # 2. Recreate the outputs with the same methods
        outputs = {
            "Original": original,
            "Gray-World": gray_world(original),
            "CLAHE": apply_clahe(original),
            "Combined": combined(original),
            "Reference": reference,
        }

        # 3. Save side-by-side figure with SSIM and mean RGB under each image
        fig, axes = plt.subplots(1, 5, figsize=(20, 4.8))
        for ax, (title, img) in zip(axes, outputs.items()):
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.axis("off")
            r, g, b = mean_rgb(img)
            subtitle = f"mean R/G/B: {r:.0f} / {g:.0f} / {b:.0f}"
            if title in ("Original", "Gray-World", "CLAHE", "Combined"):
                subtitle = f"SSIM: {float(row[f'{title} SSIM']):.3f}\n" + subtitle
            ax.set_title(f"{title}\n{subtitle}", fontsize=10)

        fig.suptitle(f"{name}  |  SSIM drop (CLAHE - Combined): {row['ssim_drop']:.3f}",
                     fontsize=12)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"{Path(name).stem}.png", dpi=120)
        plt.close(fig)

        print(f"{name:<16}{float(row['CLAHE SSIM']):>12.4f}"
              f"{float(row['Combined SSIM']):>12.4f}{row['ssim_drop']:>8.3f}")

        # 4. Keep numbers for the CSV
        entry = {
            "image": name,
            "CLAHE SSIM": row["CLAHE SSIM"],
            "Combined SSIM": row["Combined SSIM"],
            "SSIM drop": round(row["ssim_drop"], 4),
        }
        for title, img in outputs.items():
            r, g, b = mean_rgb(img)
            entry[f"{title} mean R"] = round(r, 1)
            entry[f"{title} mean G"] = round(g, 1)
            entry[f"{title} mean B"] = round(b, 1)
        summary.append(entry)

    if summary:
        csv_path = OUTPUT_DIR / "worst_cases.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=summary[0].keys())
            writer.writeheader()
            writer.writerows(summary)
        print(f"\nFigures and table saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()