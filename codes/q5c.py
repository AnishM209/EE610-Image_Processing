import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

# Set your three grayscale image paths
img_paths = {
    "Backlit":  "input/grayscale_img1.jpg",
    "Portrait": "input/grayscale_img2.jpg",
    "DarkBG":   "input/grayscale_img3.jpg",
}

out_dir = "output/q5_outputs"
os.makedirs(out_dir, exist_ok=True)

L = 256  # grayscale levels


# Manual histogram (counts and normalized)
def manual_hist(img_u8):
    hist = np.zeros(L, dtype=np.int64)
    flat = img_u8.flatten()
    for v in flat:
        hist[v] += 1
    p = hist / flat.size
    return hist, p


# Build HEQ mapping s_k = (L-1) * CDF
# (Use CDF_min to avoid mapping background-heavy images to all black)

def heq_mapping_from_hist(hist, total_pixels):
    p = hist / total_pixels
    cdf = np.cumsum(p)  # CDF in [0,1]

    # If the image has many zeros, plain (L-1)*cdf can waste levels.
    # Use cdf_min normalization (standard discrete HEQ form)
    cdf_nonzero = cdf[cdf > 0]
    cdf_min = cdf_nonzero[0] if cdf_nonzero.size > 0 else 0.0

    if (1.0 - cdf_min) < 1e-12:
        # pathological case: all pixels same intensity
        mapping = np.arange(L, dtype=np.uint8)
    else:
        s = (cdf - cdf_min) / (1.0 - cdf_min) * (L - 1)
        mapping = np.round(np.clip(s, 0, L - 1)).astype(np.uint8)

    return mapping, cdf, cdf_min


# Apply mapping using LUT (manual indexing)
def apply_lut(img_u8, lut_u8):
    # img_u8 contains values 0..255
    return lut_u8[img_u8]


# Process each image

for name, path in img_paths.items():
    f = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    f = f.astype(np.uint8)
    M, N = f.shape
    total = M * N

    # Original histogram
    hist_f, p_f = manual_hist(f)

    # Mapping + equalized image
    lut, cdf, cdf_min = heq_mapping_from_hist(hist_f, total)
    g = apply_lut(f, lut)

    # Equalized histogram
    hist_g, p_g = manual_hist(g)

    # Save images
    cv2.imwrite(os.path.join(out_dir, f"{name}_original.png"), f)
    cv2.imwrite(os.path.join(out_dir, f"{name}_equalized.png"), g)

    # (ii) Plot transformation function s_k vs r_k
    plt.figure()
    plt.plot(np.arange(L), lut)
    plt.xlabel("Input intensity $r_k$")
    plt.ylabel("Mapped intensity $s_k$")
    plt.title(f"Histogram Equalization Transform: {name}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{name}_transform.png"), dpi=200)
    plt.show()

    # -----------------------------
    # (i) Display original+hist and equalized+hist
    # -----------------------------
    plt.figure(figsize=(12, 7))

    # Original image
    plt.subplot(2, 2, 1)
    plt.imshow(f, cmap="gray", vmin=0, vmax=255)
    plt.title(f"{name}: Original")
    plt.axis("off")

    # Original normalized histogram
    plt.subplot(2, 2, 2)
    plt.plot(np.arange(L), p_f)
    plt.title(f"{name}: Normalized Histogram (Original)")
    plt.xlabel("Intensity k")
    plt.ylabel("p(r_k)")
    plt.grid(True)

    # Equalized image
    plt.subplot(2, 2, 3)
    plt.imshow(g, cmap="gray", vmin=0, vmax=255)
    plt.title(f"{name}: Equalized")
    plt.axis("off")

    # Equalized normalized histogram
    plt.subplot(2, 2, 4)
    plt.plot(np.arange(L), p_g)
    plt.title(f"{name}: Normalized Histogram (Equalized)")
    plt.xlabel("Intensity k")
    plt.ylabel("p(s_k)")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{name}_panel.png"), dpi=200)
    plt.show()

    # Print small summary for report
    print(f"\n{name}")
    print(f"Saved: {name}_panel.png, {name}_transform.png, {name}_equalized.png")
    print(f"cdf_min used = {cdf_min:.6f}")

print(f"\nAll outputs saved in: {out_dir}/")
