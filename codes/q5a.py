import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

# -----------------------------
# Paths (set your 3 grayscale images)
# -----------------------------
img_paths = {
    "Backlit": "input/grayscale_img1.jpg",
    "Portrait": "input/grayscale_img2.jpg",
    "DarkBG": "input/grayscale_img3.jpg",
}

os.makedirs("output/q5_outputs", exist_ok=True)


# Compute normalized histogram manually
def normalized_histogram(img_u8):
    # img_u8: uint8 grayscale
    hist = np.zeros(256, dtype=np.int64)
    flat = img_u8.flatten()
    for v in flat:
        hist[v] += 1
    p = hist / flat.size  # normalized
    return hist, p

def stats_from_hist(p):
    k = np.arange(256, dtype=np.float64)
    mu = np.sum(k * p)
    var = np.sum(((k - mu) ** 2) * p)
    return mu, var

def classify(mu, sigma, rmin, rmax):
    # brightness
    if mu < 85:
        bright_class = "dark"
    elif mu > 170:
        bright_class = "bright"
    else:
        bright_class = "medium"

    # contrast
    intensity_range = rmax - rmin
    if (sigma < 40) or (intensity_range < 100):
        contrast_class = "low-contrast"
    elif (sigma > 60) and (intensity_range > 150):
        contrast_class = "high-contrast"
    else:
        contrast_class = "moderate-contrast"

    return bright_class, contrast_class

# -----------------------------
# Main loop
# -----------------------------
summary = []

for name, path in img_paths.items():
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = img.astype(np.uint8)
    M, N = img.shape

    # (i) histogram
    hist, p = normalized_histogram(img)

    # (ii) stats
    mu, var = stats_from_hist(p)
    sigma = np.sqrt(var)
    rmin = int(img.min())
    rmax = int(img.max())
    rng = rmax - rmin

    # (iii) classification
    bright_class, contrast_class = classify(mu, sigma, rmin, rmax)

    summary.append((name, mu, var, sigma, rmin, rmax, rng, bright_class, contrast_class))

    # Plot normalized histogram p(r_k)
    plt.figure()
    plt.plot(np.arange(256), p)
    plt.xlabel("Intensity k")
    plt.ylabel("p(r_k)")
    plt.title(f"Normalized Histogram: {name}")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"output/q5_outputs/hist_{name}.png", dpi=200)
    plt.show()

    print(f"\n{name}")
    print(f"MxN = {M} x {N}")
    print(f"Mean (mu) = {mu:.2f}")
    print(f"Variance (sigma^2) = {var:.2f}")
    print(f"Std dev (sigma) = {sigma:.2f}")
    print(f"Intensity range = [{rmin}, {rmax}]  =>  {rng}")
    print(f"Classification: {bright_class}, {contrast_class}")

print("\nSaved histogram plots in: output/q5a_hist/")
