# Image Enhancement Pipeline

End-to-end enhancement of low-quality digital images. Diagnoses the primary degradation in each image, then applies intensity transforms and spatial filters through two complete pipelines, comparing them visually and quantitatively.

## What it does
- **Intensity / histogram operations:** gamma correction, contrast stretching, histogram equalization, CLAHE, piecewise-linear transform
- **Spatial filters:** mean, Gaussian, median, bilateral, unsharp masking, Laplacian sharpening
- **Color-space analysis:** compares CLAHE applied in RGB vs HSV vs CIE Lab (Lab L-channel is best)
- **Two pipelines:** Pipeline A (denoise-first: bilateral → CLAHE → unsharp) for noisy images; Pipeline B (contrast-first: gamma → stretch → Laplacian) for low-contrast images
- **Evaluation:** MSE, PSNR, SSIM against clean references, plus a failure-case analysis (global HE color distortion)

## Run
```bash
pip install opencv-python scikit-image numpy matplotlib
python image_enhancement.py
```
Uses scikit-image built-in sample images (no external dataset). Figures are written to `output/`.
