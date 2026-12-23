---
title: "Underwater Image Enhancement Using Classical Image Processing Techniques"
subtitle: "CENG376 Image Processing - Final Project Report"
author: "Doğa Akyıldız (220212398) - Istanbul Okan University, Computer Engineering"
date: "Instructor: Asst. Prof. Dr. Sina Alp - December 2026"
---

# Abstract

Underwater images usually look blue or green, have low contrast and lose detail, because water absorbs red light first and scatters light. This project compares four classical image processing methods for improving such images: Gray-World White Balance, CLAHE (Contrast Limited Adaptive Histogram Equalization), Gamma Correction, and a Combined method (Gray-World followed by CLAHE). No artificial intelligence or deep learning is used. All methods were evaluated on the 890 images of the UIEB (Underwater Image Enhancement Benchmark) dataset that have reference images, using PSNR and SSIM. CLAHE and the Combined method gave the best results, with almost identical mean scores (PSNR 17.65 vs. 17.64 dB, SSIM 0.8195 vs. 0.8181). The Combined method was the best method on the largest number of images, but it failed strongly on a subset of images. A failure analysis with RGB histograms and a correlation analysis indicated that the strongest failures occur mainly on images whose red channel is almost empty, where Gray-World applies a very large gain to the red channel and strong red artifacts appear. This relationship is supported by the data but was not proven to be causal. The project also includes a working user interface in which all methods can be tried on dataset images or on the user's own images.

# 1. Introduction

## 1.1 Problem

When light travels through water, it is absorbed and scattered. Red light is absorbed within the first few meters, green and blue light travel further. As a result, underwater photos:

- have a strong blue or green color cast,
- have low contrast,
- look hazy and lose detail.

These problems make underwater images harder to view and harder to use, for example in marine research, underwater inspection, or for autonomous underwater vehicles.

## 1.2 Goal

The goal of this project is to improve underwater images with classical, easy-to-understand image processing methods and to answer three questions:

1. Which method gives results that are most similar to the enhanced reference images of a standard dataset?
2. Do the results of a single image hold for a large dataset?
3. When and why does a method fail?

## 1.3 Contributions

- Implementation of four classical enhancement methods in Python.
- Evaluation on 890 UIEB images with PSNR and SSIM, including a 50-image pilot test.
- Statistical figures (mean scores, score distributions, best-method counts).
- A failure analysis of the Combined method with worst cases, RGB histograms and a correlation analysis.
- A working user interface (Streamlit) to try all methods.

# 2. Dataset

The project uses the UIEB dataset (Li et al., 2020) [1], [2]. UIEB contains 950 real underwater images. For 890 of them, the authors provide an enhanced reference image, which was chosen by volunteers from the results of several enhancement methods. The remaining 60 images are "challenging" images without reference images and are not used in this project.

The data is organized as:

```text
data/
    raw-890/         original underwater images
    reference-890/   enhanced reference images (same file names)
```

Every original image has the same size as its reference image, so no image had to be resized.

**Important:** the reference images are enhanced targets selected by people, not physical ground truth. PSNR and SSIM therefore measure how similar a result is to these targets, not the true visual quality.

# 3. Methods

All methods were implemented with OpenCV [6] and NumPy. The same parameters were used in all experiments.

## 3.1 Gray-World White Balance

The Gray-World assumption [3] says that the average color of a natural scene is gray. The method computes the mean of the blue, green and red channels, computes the average of these three means, and multiplies each channel by a gain so that its mean moves to this common value:

$$\text{gain}_c = \frac{\frac{1}{3}(\mu_B + \mu_G + \mu_R)}{\max(\mu_c,\ 10^{-6})}, \qquad I'_c = \text{clip}(\text{gain}_c \cdot I_c,\ 0,\ 255)$$

The small constant $10^{-6}$ prevents division by zero, as in the code.

In underwater images, the red mean $\mu_R$ is small, so the red gain is large. This aims to remove the blue-green color cast.

## 3.2 CLAHE

Histogram equalization spreads the pixel values over the whole range to increase contrast. CLAHE [4] does this separately in small tiles of the image (an 8 × 8 grid), so that local details become visible. A clip limit (2.0) limits how much the contrast can be increased, which reduces noise amplification. CLAHE is applied only to the lightness channel (L) in the LAB color space, so that the color information is preserved as much as possible.

## 3.3 Gamma Correction

Gamma correction changes brightness with a power curve:

$$I' = 255 \cdot \left(\frac{I}{255}\right)^{\gamma}$$

With $\gamma = 0.6$ (below 1), the image becomes brighter, especially in darker tones. A lookup table with 256 entries is used for speed.

## 3.4 Combined Method

The Combined method first applies Gray-World White Balance (to correct the color) and then CLAHE (to improve the contrast).

## 3.5 Evaluation Metrics

- **PSNR (Peak Signal-to-Noise Ratio):** measures the pixel-level difference between a result and its reference, in decibels. Higher values mean more similar images.
- **SSIM (Structural Similarity Index)** [5]: compares local brightness, contrast and structure. It ranges up to 1; higher values mean more similar structure.

Both metrics were computed with scikit-image [7] (`data_range = 255`, SSIM over the three color channels).

# 4. Experimental Setup

The experiments were run in three steps:

1. **Single-image experiment:** all methods on one image (`8_img_.png`).
2. **Pilot test:** all methods on the first 50 images (in file name order, not a random sample), to check the batch evaluation code.
3. **Full experiment:** all methods on all 890 images with reference images.

For every image and method, PSNR and SSIM with respect to the reference image were saved in a CSV file (`results/batch_all/per_image_results.csv`). The unprocessed original image was also evaluated as a baseline. The figures and analyses were created from this file.

# 5. Results

## 5.1 Single-Image Experiment

| Method | PSNR (dB) | SSIM |
|---|---|---|
| Original | 11.87 | 0.7398 |
| Gray-World | 12.92 | 0.8031 |
| CLAHE | 12.79 | 0.8072 |
| Gamma Correction | **15.28** | 0.8271 |
| Combined | 13.93 | **0.8445** |

On this image, Gamma Correction had the highest PSNR and Combined the highest SSIM. The batch experiments below show that this result does not hold for the whole dataset.

## 5.2 Pilot Test (50 Images)

| Method | Mean PSNR (dB) | Mean SSIM | Best PSNR count | Best SSIM count |
|---|---|---|---|---|
| Original | 15.63 | 0.7255 | 3 | 6 |
| Gray-World | 15.12 | 0.7165 | 6 | 4 |
| CLAHE | **16.82** | **0.8064** | **20** | **19** |
| Gamma Correction | 14.48 | 0.7017 | 9 | 4 |
| Combined | 16.52 | 0.7981 | 12 | 17 |

## 5.3 Full Experiment (890 Images)

| Method | Mean PSNR (dB) | Std PSNR | Mean SSIM | Std SSIM | Best PSNR count | Best SSIM count |
|---|---|---|---|---|---|---|
| Original | 17.36 | 4.51 | 0.7676 | 0.1280 | 149 | 149 |
| Gray-World | 16.95 | 3.53 | 0.7685 | 0.1225 | 150 | 107 |
| CLAHE | **17.65** | 3.46 | **0.8195** | 0.0869 | 243 | 262 |
| Gamma Correction | 14.32 | 2.93 | 0.7166 | 0.1236 | 70 | 50 |
| Combined | 17.64 | 3.48 | 0.8181 | 0.1126 | **278** | **322** |

"Best count" is the number of images on which a method had the highest score. When two methods have exactly the same score, the method listed first is counted.

Share of images where each method scores higher than the unprocessed original:

| Method | PSNR better | SSIM better |
|---|---|---|
| Gray-World | 52.6% | 53.9% |
| CLAHE | **63.5%** | **67.9%** |
| Gamma Correction | 19.0% | 23.5% |
| Combined | 59.9% | 64.8% |

![Mean PSNR and SSIM over 890 images (error bars: standard deviation)](../results/figures/mean_metrics.png)

![Distribution of PSNR and SSIM over 890 images (line: median, triangle: mean, dots: outliers)](../results/figures/boxplots.png)

![Number of images on which each method scored highest](../results/figures/best_counts.png)

## 5.4 Observations

- **CLAHE and Combined are the two best methods.** Their mean scores are almost identical. The difference is too small to call one of them clearly better; no statistical significance test was performed for this comparison.
- **Combined wins most often, CLAHE is the most stable.** Combined is the best method on the largest number of images (322 by SSIM), but CLAHE has the highest means, the smallest SSIM standard deviation (0.0869), and improves on the original image most often (67.9% by SSIM).
- **Combined has many low SSIM outliers** (around 0.4-0.6 in the box plot), which suggests that it fails strongly on a subset of images. This is analyzed in Section 6.
- **Gamma Correction (with the tested value γ = 0.6) scores lower than the original image on average** and improves on the original in fewer than a quarter of the images. Other gamma values were not evaluated.
- **Gray-World alone changes the mean scores only slightly.**
- **The single-image result did not generalize:** on `8_img_.png`, Gamma (γ = 0.6) had the highest PSNR, but on 890 images it was the weakest method. This shows why an evaluation on many images is necessary.
- Some original images reach very high PSNR values (up to about 48 dB), which means that some reference images are very close to their originals. None of the tested methods reaches such values; this may explain part of the 149 images where the original scores best, but this was not analyzed further.

# 6. Failure Analysis: Why Does Combined Sometimes Fail?

Combined is Gray-World followed by CLAHE. The only difference between Combined and CLAHE is therefore the Gray-World step. The images where Combined is much worse than CLAHE are therefore used to investigate possible negative effects of the Gray-World step.

## 6.1 Worst Cases

The six images with the largest SSIM drop (CLAHE SSIM − Combined SSIM):

| Image | CLAHE SSIM | Combined SSIM | SSIM drop |
|---|---|---|---|
| `139_img_.png` | 0.6730 | 0.2477 | 0.425 |
| `544_img_.png` | 0.7070 | 0.3820 | 0.325 |
| `545_img_.png` | 0.7077 | 0.3906 | 0.317 |
| `861_img_.png` | 0.7032 | 0.4069 | 0.296 |
| `563_img_.png` | 0.7052 | 0.4187 | 0.287 |
| `392_img_.png` | 0.7762 | 0.4899 | 0.286 |

![Worst case 139_img_.png: Original, Gray-World, CLAHE, Combined and Reference with SSIM and mean R/G/B values](../results/worst_cases/139_img_.png)

In all six cases, the Gray-World and Combined results show strong red speckle artifacts. In the original images, the mean red value is only between 1.0 and 4.3 (out of 255).

## 6.2 RGB Histogram Analysis

| Image | Type | Gray-World red gain | Red = 0 in original | Red = 255 after Gray-World |
|---|---|---|---|---|
| `139_img_.png` | worst | ×67.9 | 35.9% | 12.4% |
| `544_img_.png` | worst | ×91.5 | 54.7% | 12.4% |
| `545_img_.png` | worst | ×87.6 | 54.7% | 13.2% |
| `861_img_.png` | worst | ×29.3 | 21.2% | 6.3% |
| `563_img_.png` | worst | ×51.2 | 50.9% | 8.0% |
| `392_img_.png` | worst | ×14.4 | 14.6% | 2.2% |
| `909_img_.png` | comparison example (Combined beats CLAHE the most) | ×2.2 | 0.0% | 0.0% |

![RGB histograms of 139_img_.png (log scale)](../results/histograms/139_img__hist.png)

In the worst cases, the red channel of the original image is almost empty: most red values are between 0 and 20, and a large share is exactly 0. Gray-World multiplies the red channel by a very large gain (×14 to ×92). Because only a few distinct red values exist, the result contains only a few widely spaced red levels (the comb-like red histogram after Gray-World), and part of the channel saturates at 255. These observations suggest that this quantization and saturation of the red channel contribute to the red artifacts. In the comparison example `909_img_.png`, where Combined beats CLAHE the most, the red gain is low (×2.2) and neither effect occurs. This image is only an illustrative example, not an independent experimental control. The reference images contain red information across the whole intensity range, which an almost empty red channel cannot provide.

## 6.3 Red Gain vs. SSIM Drop (All 890 Images)

To check whether this pattern holds beyond the six examples, the red gain of Gray-World was computed for all 890 images and compared with the SSIM drop of Combined relative to CLAHE.

| Gray-World red gain | Images | Mean SSIM drop (CLAHE − Combined) |
|---|---|---|
| below ×1.5 | 454 | −0.0068 |
| ×1.5 – ×3 | 247 | −0.0246 |
| ×3 – ×10 | 123 | 0.0034 |
| ×10 or higher | 66 | **0.1507** |

Spearman rank correlation between red gain and SSIM drop: **ρ = 0.127, p = 1.53 × 10⁻⁴**.

![Gray-World red gain vs. SSIM drop for all 890 images](../results/histograms/red_gain_vs_ssim_drop.png)

The relationship is weak but statistically significant. The largest SSIM drops occur in the highest red gain group (×10 or higher, 66 images, 7.4% of the dataset), where Combined loses 0.15 SSIM on average compared with CLAHE. For images with a low red gain (below ×3, 701 images), Combined scores slightly higher than CLAHE on average; a low red gain does not guarantee a good result for every individual image (several low-gain images in the scatter plot lie above zero). The group limits (×1.5, ×3, ×10) were chosen for this analysis; ×10 is not a validated threshold. The grouped results suggest that the effect is concentrated at high gains rather than spread evenly over the whole range, which may be one reason for the low correlation coefficient.

## 6.4 Conclusion of the Analysis

The strongest failures of the Combined method occur on images whose red channel is almost empty. In these images, Gray-World applies a very large gain, the red channel is quantized into a few levels and partly saturated, and strong red artifacts appear, which are more visible after CLAHE. On images with a low red gain, Combined scores slightly higher than CLAHE on average, although this does not hold for every individual image. These findings support the proposed mechanism, but they are based on correlation and visual inspection, not on a controlled causal experiment. A causal relationship between the red gain and the failures has therefore not been proven.

# 7. User Interface

The project includes a user interface built with Streamlit [8] (`app.py`). It runs in the web browser on the local computer and does not need an internet connection.

```bash
pip install -r requirements.txt
streamlit run app.py
```

**Features:**

- **Image source:** choose any of the 890 UIEB images, or upload your own image (PNG, JPG, BMP).
- **Side-by-side results:** Original, Gray-World, CLAHE, Gamma Correction, Combined, and the UIEB reference image (if available).
- **Adjustable parameters:** CLAHE clip limit and gamma value. The app shows a note when the parameters differ from the experiment settings.
- **Red gain warning:** the app shows the Gray-World red gain of the selected image and warns when it is above ×10, the group in which the failure analysis found the largest drops. The warning is a guide, not a guaranteed prediction.
- **Metrics:** PSNR and SSIM of every method with respect to the reference image, and the best method.
- **Download:** every enhanced image can be downloaded.
- **Experiment results:** the summary table and all figures of the 890-image experiment.
- **Method explanations** in simple language.

The app uses the same functions as the batch evaluation (`batch_evaluate.py`). With the default parameters (clip limit 2.0, gamma 0.6), it produces the same scores as the experiments; for example, the values for `139_img_.png` in Figure 8 match the batch results exactly. With other parameter values, the scores differ from the experiments.

![User interface: a UIEB image with a moderate red gain (909_img_.png)](images/ui_overview.png)

![User interface: results and PSNR/SSIM table for the worst case 139_img_.png](images/ui_metrics.png)

# 8. Discussion

**CLAHE vs. Combined.** CLAHE is the most reliable method in this study: it rarely makes an image much worse. Combined can give the best result on many images because it also corrects the color, but it carries the risk of Gray-World on images with an almost empty red channel. The choice therefore depends on the image: for images with a normal red channel, Combined is a good choice; for deep-water images with almost no red, CLAHE alone is safer.

**Gamma Correction.** With the tested value γ = 0.6, gamma correction brightens the image, but it does not correct the color cast or the local contrast, which are the main problems of most UIEB images. Its low scores suggest that brightening alone with this setting is not enough for UIEB images; other gamma values were not evaluated.

**Metrics.** PSNR and SSIM measure similarity to the UIEB references. These references were selected by people from the outputs of other enhancement methods, so a method can produce a visually acceptable image that still has a low score. The scores should therefore be read together with visual inspection.

# 9. Limitations

- PSNR and SSIM measure similarity to the UIEB reference images, not perceptual quality.
- When two methods have exactly the same score on an image, the "best method" count is given to the method listed first.
- The pilot test used the first 50 images in file name order, not a random sample.
- No statistical significance test was performed for the comparison between CLAHE and Combined.
- The failure mechanism is supported by histograms, visual inspection and a correlation analysis, but it was not tested with a controlled experiment.
- Only one parameter setting was evaluated for each method (clip limit 2.0, 8 × 8 tiles, gamma 0.6).

# 10. Conclusion and Future Work

This project compared four classical methods for underwater image enhancement on 890 UIEB images. CLAHE and the Combined method (Gray-World + CLAHE) gave the best and almost identical mean scores. CLAHE was the most stable method, while Combined was the best method on the largest number of images. Gamma Correction with γ = 0.6 did not improve the images on average. A result on a single image did not generalize to the full dataset, which shows the importance of large-scale evaluation. The failure analysis indicated that the strongest failures of the Combined method occur mainly on images whose red channel is almost empty, where Gray-World applies a very large gain to the red channel. This relationship is supported by histograms, visual inspection and a correlation analysis, but it was not proven to be causal.

**Future work:**

- Limit the Gray-World gain, or apply Gray-World only when the red gain is below a threshold, and evaluate whether this reduces the failure cases. This would also serve as a controlled test of the proposed failure mechanism.
- Test the significance of the difference between CLAHE and Combined with a paired statistical test.
- Evaluate more parameter settings and add no-reference underwater quality metrics.

# References

1. C. Li, C. Guo, W. Ren, R. Cong, J. Hou, S. Kwong and D. Tao, "An Underwater Image Enhancement Benchmark Dataset and Beyond," *IEEE Transactions on Image Processing*, vol. 29, pp. 4376-4389, 2020.
2. UIEB dataset: https://li-chongyi.github.io/proj_benchmark.html
3. G. Buchsbaum, "A spatial processor model for object colour perception," *Journal of the Franklin Institute*, vol. 310, no. 1, pp. 1-26, 1980.
4. K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization," in *Graphics Gems IV*, Academic Press, 1994, pp. 474-485.
5. Z. Wang, A. C. Bovik, H. R. Sheikh and E. P. Simoncelli, "Image quality assessment: from error visibility to structural similarity," *IEEE Transactions on Image Processing*, vol. 13, no. 4, pp. 600-612, 2004.
6. OpenCV documentation: https://docs.opencv.org/
7. scikit-image documentation: https://scikit-image.org/
8. Streamlit documentation: https://docs.streamlit.io/

\newpage

# Appendix: Project Files

All source code, results, this report and the presentation are available in the GitHub repository: <https://github.com/akyildizdoga/underwater-image-enhancement>

| File | Description |
|---|---|
| `app.py` | Streamlit user interface. |
| `batch_evaluate.py` | Applies all methods to many images and computes PSNR and SSIM. |
| `plot_results.py` | Creates the mean metric, box plot and best-count figures. |
| `inspect_worst_cases.py` | Finds and visualizes the worst cases of Combined vs. CLAHE. |
| `analyze_histograms.py` | RGB histograms and red gain vs. SSIM drop analysis. |
| `gray_world.py`, `clahe.py`, `gamma.py`, `combined.py` | Single-image versions of the methods. |
| `evaluate.py` | Single-image PSNR/SSIM comparison. |
| `test_setup.py`, `test_images.py` | Environment and dataset checks. |
| `requirements.txt` | Required Python packages. |
