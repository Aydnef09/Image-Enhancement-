import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os
from skimage import data as skdata
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import mean_squared_error as mse_sk
from skimage.util import random_noise

# ─── Output directory ────────────────────────────────────────────────────────
OUT = "/home/claude/output"
os.makedirs(OUT, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# 1. DATASET PREPARATION
# ═══════════════════════════════════════════════════════════════════════════════

def load_dataset():
    """Load 8 sample images from scikit-image built-in dataset."""
    # Color images (RGB)
    astronaut = skdata.astronaut()          # 512x512 RGB portrait
    coffee    = skdata.coffee()             # 400x600 RGB still life
    cat       = skdata.cat()               # RGB cat photo

    # Grayscale images
    camera = skdata.camera()               # 512x512 grayscale
    coins = skdata.coins()                 # 303x384 grayscale
    moon   = skdata.moon()                 # 512x512 grayscale
    horse = skdata.horse()                 # binary → uint8
    chelsea = skdata.chelsea()             # RGB cat

    datasets = {
        "astronaut": astronaut,
        "coffee":    coffee,
        "cat":       cat,
        "chelsea":   chelsea,
        "camera":    camera,
        "coins":     coins,
        "moon":      moon,
        "horse":     (horse.astype(np.uint8) * 255),
    }
    return datasets
def add_degradation(img, mode="low_contrast"):
    """Apply synthetic degradation to a clean image."""
    img = img.astype(np.float64)
    if mode == "low_contrast":
        # Compress dynamic range → [50, 180]
        out = img / 255.0 * 130 + 50
        return np.clip(out, 0, 255).astype(np.uint8)
    elif mode == "gaussian_noise":
        noisy = random_noise(img / 255.0, mode='gaussian', var=0.02)
        return np.clip(noisy * 255, 0, 255).astype(np.uint8)
    elif mode == "sp_noise":
        noisy = random_noise(img / 255.0, mode='s&p', amount=0.05)
        return np.clip(noisy * 255, 0, 255).astype(np.uint8)
    elif mode == "blur":
        if img.ndim == 3:
            return cv2.GaussianBlur(img.astype(np.uint8), (9, 9), 3)
        return cv2.GaussianBlur(img.astype(np.uint8), (9, 9), 3)
    return img.astype(np.uint8)

# ═══════════════════════════════════════════════════════════════════════════════
# 2. INTENSITY / HISTOGRAM OPERATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def gamma_correction(img, gamma=0.5):
    """Apply gamma correction: out = (in/255)^gamma * 255"""
    lut = np.array([(i / 255.0) ** gamma * 255 for i in range(256)], dtype=np.uint8)
    if img.ndim == 3:
        return cv2.LUT(img, lut)
    return cv2.LUT(img, lut)

def contrast_stretching(img):
    """Linear contrast stretch to [0, 255] using 2nd–98th percentile."""
    if img.ndim == 3:
        out = np.zeros_like(img)
        for c in range(3):
            ch = img[:, :, c].astype(float)
            p2, p98 = np.percentile(ch, 2), np.percentile(ch, 98)
            stretched = (ch - p2) / (p98 - p2 + 1e-6) * 255
            out[:, :, c] = np.clip(stretched, 0, 255).astype(np.uint8)
        return out
    else:
        ch = img.astype(float)
        p2, p98 = np.percentile(ch, 2), np.percentile(ch, 98)
        stretched = (ch - p2) / (p98 - p2 + 1e-6) * 255
        return np.clip(stretched, 0, 255).astype(np.uint8)

def histogram_equalization(img):
    """Global histogram equalization."""
    if img.ndim == 3:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
        ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
    return cv2.equalizeHist(img)

def clahe(img, clip_limit=2.0, tile_size=(8, 8)):
    """CLAHE — Contrast Limited Adaptive Histogram Equalization."""
    clahe_obj = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)
    if img.ndim == 3:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = clahe_obj.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return clahe_obj.apply(img)

def piecewise_linear(img, r1=50, s1=0, r2=200, s2=255):
    """Piecewise linear intensity transform (3-segment)."""
    lut = np.zeros(256, dtype=np.uint8)
    for i in range(256):
        if i < r1:
            lut[i] = int(s1 / (r1 + 1e-6) * i)
        elif i < r2:
            lut[i] = int(s1 + (s2 - s1) / (r2 - r1 + 1e-6) * (i - r1))
        else:
            lut[i] = int(s2 + (255 - s2) / (255 - r2 + 1e-6) * (i - r2))
    lut = np.clip(lut, 0, 255).astype(np.uint8)
    if img.ndim == 3:
        return cv2.LUT(img, lut)
    return cv2.LUT(img, lut)

# ═══════════════════════════════════════════════════════════════════════════════
# 3. SPATIAL FILTERS
# ═══════════════════════════════════════════════════════════════════════════════

def mean_filter(img, k=5):
    return cv2.blur(img, (k, k))

def gaussian_filter(img, k=5, sigma=1.5):
    return cv2.GaussianBlur(img, (k, k), sigma)

def median_filter(img, k=5):
    return cv2.medianBlur(img, k)

def bilateral_filter(img, d=9, sigma_color=75, sigma_space=75):
    if img.ndim == 3:
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        filtered = cv2.bilateralFilter(bgr, d, sigma_color, sigma_space)
        return cv2.cvtColor(filtered, cv2.COLOR_BGR2RGB)
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)

def unsharp_masking(img, k=5, sigma=1.0, amount=1.5):
    blurred = cv2.GaussianBlur(img.astype(float), (k, k), sigma)
    sharpened = img.astype(float) + amount * (img.astype(float) - blurred)
    return np.clip(sharpened, 0, 255).astype(np.uint8)

def laplacian_sharpening(img):
    if img.ndim == 3:
        img_f = img.astype(float)
        result = np.zeros_like(img_f)
        for c in range(3):
            lap = cv2.Laplacian(img[:, :, c], cv2.CV_64F)
            result[:, :, c] = img_f[:, :, c] - lap
        return np.clip(result, 0, 255).astype(np.uint8)
    lap = cv2.Laplacian(img, cv2.CV_64F)
    sharpened = img.astype(float) - lap
    return np.clip(sharpened, 0, 255).astype(np.uint8)

# ═══════════════════════════════════════════════════════════════════════════════
# 4. ENHANCEMENT PIPELINES
# ═══════════════════════════════════════════════════════════════════════════════

def pipeline_A(img):
    """
    Pipeline A — Denoising-first (for noisy, low-contrast images):
    1. Bilateral filter (edge-preserving denoise)
    2. CLAHE on L channel (adaptive contrast)
    3. Unsharp masking   (mild sharpening)
    """
    step1 = bilateral_filter(img)
    step2 = clahe(step1)
    step3 = unsharp_masking(step2, amount=1.2)
    return step1, step2, step3

def pipeline_B(img):
    """
    Pipeline B — Contrast-first (for low-contrast, no heavy noise):
    1. Gamma correction (lift shadows)
    2. Contrast stretching (full range expansion)
    3. Laplacian sharpening (edge enhancement)
    """
    step1 = gamma_correction(img, gamma=0.6)
    step2 = contrast_stretching(step1)
    step3 = laplacian_sharpening(step2)
    return step1, step2, step3

# ═══════════════════════════════════════════════════════════════════════════════
# 5. QUALITY METRICS
# ═══════════════════════════════════════════════════════════════════════════════

def compute_metrics(ref, test):
    """Compute MSE, PSNR, SSIM between reference and test image."""
    ref_f = ref.astype(float)
    test_f = test.astype(float)
    mse_val = float(np.mean((ref_f - test_f) ** 2))
    psnr_val = float(psnr(ref, test, data_range=255))
    if ref.ndim == 3:
        ssim_val = float(ssim(ref, test, data_range=255, channel_axis=2))
    else:
        ssim_val = float(ssim(ref, test, data_range=255))
    return {"MSE": round(mse_val, 2),
        "PSNR": round(psnr_val, 2),
        "SSIM": round(ssim_val, 4)}

# ═══════════════════════════════════════════════════════════════════════════════
# 6. VISUALIZATION HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def save_fig(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f" Saved: {path}")
    return path

def show_image(ax, img, title, cmap=None):
    if img.ndim == 2:
        ax.imshow(img, cmap='gray' if cmap is None else cmap)
    else:
        ax.imshow(img)
    ax.set_title(title, fontsize=9)
    ax.axis('off')

def plot_histogram(ax, img, title, color='steelblue'):
    ax.set_title(title, fontsize=9)
    if img.ndim == 3:
        for c, col in enumerate(['red', 'green', 'blue']):
            hist = cv2.calcHist([img], [c], None, [256], [0, 256])
            ax.plot(hist, color=col, alpha=0.7, linewidth=0.8)
    else:
        hist = cv2.calcHist([img], [0], None, [256], [0, 256])
        ax.fill_between(range(256), hist.flatten(), alpha=0.6, color=color)
    ax.set_xlim([0, 256])
    ax.set_ylabel("Count", fontsize=7)
    ax.set_xlabel("Intensity", fontsize=7)
    ax.tick_params(labelsize=7)

# ═══════════════════════════════════════════════════════════════════════════════
# 7. FIGURE GENERATION
# ═══════════════════════════════════════════════════════════════════════════════

def fig1_dataset_overview(datasets):
    """Figure 1 — Dataset overview."""
    imgs = list(datasets.items())[:8]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    fig.suptitle("Figure 1 – Dataset Overview (8 Sample Images)", fontsize=12, fontweight='bold')
    for ax, (name, img) in zip(axes.flatten(), imgs):
        show_image(ax, img, name)
    plt.tight_layout()
    return save_fig(fig, "fig1_dataset_overview.png")

def fig2_intensity_transforms(img_gray):
    """Figure 2 — Intensity transformations comparison."""
    gc = gamma_correction(img_gray, 0.5)
    cs = contrast_stretching(img_gray)
    he   = histogram_equalization(img_gray)
    cl   = clahe(img_gray)
    pw   = piecewise_linear(img_gray)

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("Figure 2 – Intensity Transformation Comparison (camera)", fontsize=12,
fontweight='bold')
    gs = GridSpec(3, 6, figure=fig, hspace=0.4, wspace=0.3)

    pairs = [
        (img_gray, "Input"),
        (gc,       "Gamma (γ=0.5)"),
        (cs,       "Contrast Stretch"),
        (he,       "Hist. Equalization"),
        (cl,       "CLAHE"),
        (pw,       "Piecewise Linear"),
    ]
    for i, (im, title) in enumerate(pairs):
        ax_img = fig.add_subplot(gs[0, i])
        ax_hist = fig.add_subplot(gs[1, i])
        show_image(ax_img, im, title)
        plot_histogram(ax_hist, im, "")

    # LUT curves
    ax_lut = fig.add_subplot(gs[2, :])
    x = np.arange(256)
    gamma_lut = [(i / 255.0) ** 0.5 * 255 for i in x]
    ax_lut.plot(x, x,          label="Identity",        linestyle='--', color='gray')
    ax_lut.plot(x, gamma_lut, label="Gamma (γ=0.5)",    color='orange')
    # Contrast stretch LUT
    p2, p98 = np.percentile(img_gray, 2), np.percentile(img_gray, 98)
    cs_lut = np.clip((x - p2) / (p98 - p2 + 1e-6) * 255, 0, 255)
    ax_lut.plot(x, cs_lut,     label="Contrast Stretch", color='green')
    ax_lut.set_xlabel("Input intensity"); ax_lut.set_ylabel("Output intensity")
    ax_lut.set_title("LUT Curves"); ax_lut.legend(fontsize=8)

    return save_fig(fig, "fig2_intensity_transforms.png")

def fig3_spatial_filters(img_noisy):
    """Figure 3 — Spatial filter comparison."""
    results = [
        (img_noisy,                 "Noisy Input"),
        (mean_filter(img_noisy),    "Mean (5×5)"),
        (gaussian_filter(img_noisy),"Gaussian (5×5, σ=1.5)"),
        (median_filter(img_noisy), "Median (5×5)"),
        (bilateral_filter(img_noisy),"Bilateral"),
        (unsharp_masking(img_noisy),"Unsharp Masking"),
        (laplacian_sharpening(img_noisy),"Laplacian Sharp."),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    fig.suptitle("Figure 3 – Spatial Filter Comparison (astronaut + Gaussian noise)",
fontsize=12, fontweight='bold')
    for ax, (im, title) in zip(axes.flatten(), results):
        show_image(ax, im, title)
    axes.flatten()[-1].axis('off')
    plt.tight_layout()
    return save_fig(fig, "fig3_spatial_filters.png")

def fig4_pipeline_comparison(img_color):
    """Figure 4 — Pipeline A vs Pipeline B."""
    deg = add_degradation(img_color, "low_contrast")
    a1, a2, a3 = pipeline_A(deg)
    b1, b2, b3 = pipeline_B(deg)

    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    fig.suptitle("Figure 4 – Pipeline A vs Pipeline B (coffee image, low-contrast degradation)",
        fontsize=12, fontweight='bold')

    row_A = [(img_color, "Original"), (deg, "Degraded"),
        (a1, "A-Step1: Bilateral"), (a2, "A-Step2: CLAHE"), (a3, "A-Final")]
    row_B = [(img_color, "Original"), (deg, "Degraded"),
        (b1, "B-Step1: Gamma"), (b2, "B-Step2: CS"), (b3, "B-Final")]

    for ax, (im, title) in zip(axes[0], row_A):
        show_image(ax, im, title)
    for ax, (im, title) in zip(axes[1], row_B):
        show_image(ax, im, title)

    axes[0, 0].set_ylabel("Pipeline A", fontsize=10, fontweight='bold')
    axes[1, 0].set_ylabel("Pipeline B", fontsize=10, fontweight='bold')
    plt.tight_layout()
    return save_fig(fig, "fig4_pipeline_comparison.png")

def fig5_color_space_comparison(img_color):
    """Figure 5 — Grayscale vs RGB vs HSV vs Lab CLAHE."""
    gray = cv2.cvtColor(img_color, cv2.COLOR_RGB2GRAY)
    clahe_obj = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    # RGB channel-wise CLAHE
    rgb_eq = np.stack([clahe_obj.apply(img_color[:, :, c]) for c in range(3)], axis=2)

    # HSV — equalize V
    hsv = cv2.cvtColor(img_color, cv2.COLOR_RGB2HSV)
    hsv[:, :, 2] = clahe_obj.apply(hsv[:, :, 2])
    hsv_eq = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    # Lab — equalize L
    lab = cv2.cvtColor(img_color, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = clahe_obj.apply(lab[:, :, 0])
    lab_eq = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    # Grayscale CLAHE
    gray_eq = clahe_obj.apply(gray)

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.suptitle("Figure 5 – Color Space Comparison: CLAHE on Different Channels",
        fontsize=12, fontweight='bold')

    show_image(axes[0, 0], img_color, "Original (RGB)")
    show_image(axes[0, 1], gray,      "Grayscale")
    show_image(axes[0, 2], gray_eq,   "Grayscale + CLAHE")
    show_image(axes[1, 0], rgb_eq,    "RGB channel-wise CLAHE\n(color distortion!)")
    show_image(axes[1, 1], hsv_eq,    "HSV – equalize V\n(some saturation shift)")
    show_image(axes[1, 2], lab_eq,    "Lab – equalize L ✓\n(perceptually best)")

    plt.tight_layout()
    return save_fig(fig, "fig5_color_space_comparison.png")

def fig6_metrics_table(datasets):
    """Figure 6 — Quantitative results table for 4 images."""
    test_pairs = [
        ("camera",    datasets["camera"],    "low_contrast"),
        ("coins",     datasets["coins"],     "gaussian_noise"),
        ("moon",      datasets["moon"],      "sp_noise"),
        ("astronaut", datasets["astronaut"], "blur"),
    ]

    rows = []
    for name, ref, deg_mode in test_pairs:
        is_color = ref.ndim == 3
        deg = add_degradation(ref, deg_mode)

        # Pipeline A output
        if is_color:
            _, _, enh_A = pipeline_A(deg)
            _, _, enh_B = pipeline_B(deg)
        else:
            # For grayscale, apply ops directly
            enh_A = clahe(bilateral_filter(deg))
            enh_B = contrast_stretching(gamma_correction(deg, 0.6))
            if enh_A.ndim == 3:
                enh_A = cv2.cvtColor(enh_A, cv2.COLOR_RGB2GRAY)
            if enh_B.ndim == 3:
                enh_B = cv2.cvtColor(enh_B, cv2.COLOR_RGB2GRAY)

        m_deg   = compute_metrics(ref, deg)
        m_A     = compute_metrics(ref, enh_A)
        m_B     = compute_metrics(ref, enh_B)
        rows.append([name, deg_mode,
            m_deg["MSE"], m_deg["PSNR"],   m_deg["SSIM"],
            m_A["MSE"],    m_A["PSNR"],    m_A["SSIM"],
            m_B["MSE"],    m_B["PSNR"],    m_B["SSIM"]])

    # Draw table
    col_labels = ["Image", "Degradation",
        "MSE↓", "PSNR↑", "SSIM↑",
        "MSE↓", "PSNR↑", "SSIM↑",
        "MSE↓", "PSNR↑", "SSIM↑"]
    fig, ax = plt.subplots(figsize=(16, 4))
    ax.axis('off')
    tbl = ax.table(cellText=rows, colLabels=col_labels, loc='center', cellLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 2.2)

    # Header coloring
    header_colors = (['#2E5E8E'] * 2 +
        ['#C0392B'] * 3 +
        ['#1A7A4A'] * 3 +
        ['#6B3A8C'] * 3)
    row_colors = (['#D5E8F0'] * 2 +
        ['#FAD7D7'] * 3 +
        ['#D7F2E4'] * 3 +
        ['#EAD7F2'] * 3)
    for j, (hc, rc) in enumerate(zip(header_colors, row_colors)):
        tbl[0, j].set_facecolor(hc)
        tbl[0, j].set_text_props(color='white', fontweight='bold')
        for i in range(1, len(rows) + 1):
            tbl[i, j].set_facecolor(rc)

    ax.set_title("Figure 6 – Quantitative Metrics\n"
        " Red = Degraded | Green = Pipeline A     |   Purple = Pipeline B",
        fontsize=11, fontweight='bold', pad=20)
    return save_fig(fig, "fig6_metrics_table.png")

def fig7_failure_case(img_color):
    """Figure 7 — Failure case: HE improves contrast but distorts colors."""
    deg = add_degradation(img_color, "low_contrast")
    he = histogram_equalization(deg)    # Global HE on each channel
    cl = clahe(deg)                     # CLAHE on L (good)

    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    fig.suptitle("Figure 7 – Failure Case: Global HE Causes Color Distortion",
        fontsize=12, fontweight='bold')
    show_image(axes[0], deg, "Degraded (low contrast)")
    show_image(axes[1], he, "Global HE (contrast OK,\nbut color distorted ⚠)")
    show_image(axes[2], cl, "CLAHE on L channel\n(contrast + colors OK ✓)")
    plt.tight_layout()
    return save_fig(fig, "fig7_failure_case.png")

# ═══════════════════════════════════════════════════════════════════════════════
# 8. MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Loading dataset...")
    datasets = load_dataset()

    img_gray = datasets["camera"]
    img_color = datasets["coffee"]
    img_noisy = add_degradation(datasets["astronaut"], "gaussian_noise")

    print("Generating figures...")
    fig1_dataset_overview(datasets)
    fig2_intensity_transforms(img_gray)
    fig3_spatial_filters(img_noisy)
    fig4_pipeline_comparison(img_color)
    fig5_color_space_comparison(img_color)
    fig6_metrics_table(datasets)
    fig7_failure_case(img_color)

    print("\nAll figures saved to:", OUT)
print("Done!")
