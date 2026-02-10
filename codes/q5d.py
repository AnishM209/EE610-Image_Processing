import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

L = 256


# Load backlit grayscale image
img_path = "input/grayscale_img1.jpg"   # backlit grayscale
f = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

f = f.astype(np.float32)
M, N = f.shape

out_dir = "output/q5_outputs"
os.makedirs(out_dir, exist_ok=True)

# Manual normalized histogram
def norm_hist(img_u8):
    hist = np.zeros(L, dtype=np.int64)
    flat = img_u8.flatten()
    for v in flat:
        hist[v] += 1
    p = hist / flat.size
    return hist, p


# Stats: mean, variance, range

def stats(img_u8):
    img = img_u8.astype(np.float64)
    mu = np.mean(img)
    var = np.mean((img - mu) ** 2)
    rmin = int(np.min(img_u8))
    rmax = int(np.max(img_u8))
    dr = rmax - rmin
    return mu, var, rmin, rmax, dr


# 1) Contrast stretching: map [rmin, rmax] -> [0,255]

def contrast_stretch(img_f32):
    rmin = np.min(img_f32)
    rmax = np.max(img_f32)
    if (rmax - rmin) < 1e-12:
        s = np.zeros_like(img_f32)
    else:
        s = (img_f32 - rmin) * 255.0 / (rmax - rmin)
    return np.clip(s, 0, 255).astype(np.uint8)

# 2) Log transform: s = c * log(1+r), choose c so max maps to 255

def log_transform(img_f32):
    rmax = np.max(img_f32)
    c = 255.0 / np.log(1.0 + rmax)
    s = c * np.log(1.0 + img_f32)
    return np.clip(s, 0, 255).astype(np.uint8)


# 3) Histogram equalization from scratch (CDF with cdf_min)
def hist_equalize(img_u8):
    hist = np.zeros(L, dtype=np.int64)
    flat = img_u8.flatten()
    for v in flat:
        hist[v] += 1
    p = hist / flat.size
    cdf = np.cumsum(p)

    cdf_nonzero = cdf[cdf > 0]
    cdf_min = cdf_nonzero[0] if cdf_nonzero.size > 0 else 0.0

    if (1.0 - cdf_min) < 1e-12:
        lut = np.arange(L, dtype=np.uint8)
    else:
        s = (cdf - cdf_min) / (1.0 - cdf_min) * (L - 1)
        lut = np.round(np.clip(s, 0, L - 1)).astype(np.uint8)

    g = lut[img_u8]
    return g, lut


# Compute all outputs

f_u8 = np.clip(f, 0, 255).astype(np.uint8)

g_cs = contrast_stretch(f)
g_log = log_transform(f)
g_heq, lut = hist_equalize(f_u8)

# Save images
cv2.imwrite(os.path.join(out_dir, "backlit_original.png"), f_u8)
cv2.imwrite(os.path.join(out_dir, "backlit_contrast_stretch.png"), g_cs)
cv2.imwrite(os.path.join(out_dir, "backlit_log.png"), g_log)
cv2.imwrite(os.path.join(out_dir, "backlit_heq.png"), g_heq)


# Display + histograms
def show_image_and_hist(img_u8, title, save_name):
    hist, p = norm_hist(img_u8)

    plt.figure(figsize=(10,4))

    plt.subplot(1,2,1)
    plt.imshow(img_u8, cmap="gray", vmin=0, vmax=255)
    plt.title(title)
    plt.axis("off")

    plt.subplot(1,2,2)
    plt.plot(np.arange(L), p)
    plt.title(f"Normalized histogram: {title}")
    plt.xlabel("Intensity k")
    plt.ylabel("p(k)")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, save_name), dpi=200)
    plt.show()

show_image_and_hist(f_u8,  "Original (Backlit)", "panel_original.png")
show_image_and_hist(g_cs,  "Contrast Stretching", "panel_contrast_stretch.png")
show_image_and_hist(g_log, "Log Transform", "panel_log.png")
show_image_and_hist(g_heq, "Histogram Equalization", "panel_heq.png")


# Print numeric comparison

methods = {
    "Original": f_u8,
    "ContrastStretch": g_cs,
    "Log": g_log,
    "HistEq": g_heq
}

print("\n--- Backlit Enhancement Comparison ---")
print("Method               Var (sigma^2)     DynamicRange")
print("-----------------------------------------------")
for m, img in methods.items():
    mu, var, rmin, rmax, dr = stats(img)
    print(f"{m:<20s} {var:>12.2f} {dr:>15d}")

print(f"\nSaved all outputs in: {out_dir}/")