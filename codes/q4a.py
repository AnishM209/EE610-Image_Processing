import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

L = 256  # grayscale levels

# Load grayscale images
paths = {
    "Backlit": "input/grayscale_img1.jpg",
    "Portrait": "input/grayscale_img2.jpg",
    "DarkBG": "input/grayscale_img3.jpg",
}

imgs = {}
for name, p in paths.items():
    im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    imgs[name] = im.astype(np.float32)

# Transforms (NumPy only)

def img_negative(r):
    # s = (L-1) - r
    return (L - 1) - r

def log_transform(r):
    # s = c * log(1 + r)
    # choose c so that max maps to L-1:
    # c = (L-1) / log(1 + (L-1))
    c = (L - 1) / np.log(1 + (L - 1))
    return c * np.log(1 + r)

def power_law(r, gamma):
    # s = c * r^gamma
    # choose c so that max maps to L-1:
    # c = (L-1) / (L-1)^gamma = (L-1)^(1-gamma)
    c = (L - 1) ** (1 - gamma)
    return c * (r ** gamma)

def to_u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)

# -----------------------------
# Apply transforms + save
# -----------------------------
out_dir = "output/q4_outputs"
os.makedirs(out_dir, exist_ok=True)

results = {}  # results[name][transform] = image_u8

for name, r in imgs.items():
    results[name] = {}

    results[name]["Original"] = to_u8(r)
    results[name]["Negative"] = to_u8(img_negative(r))
    results[name]["Log"] = to_u8(log_transform(r))
    results[name]["Gamma_0.4"] = to_u8(power_law(r, 0.4))
    results[name]["Gamma_2.5"] = to_u8(power_law(r, 2.5))

    # Save each output (allowed)
    for tname, im_u8 in results[name].items():
        cv2.imwrite(os.path.join(out_dir, f"{name}_{tname}.png"), im_u8)

print(f"Saved all outputs in: {out_dir}/")

# -----------------------------
# Display all results properly
# rows = images, cols = transforms
# -----------------------------
transform_order = ["Original", "Negative", "Log", "Gamma_0.4", "Gamma_2.5"]
image_order = ["Backlit", "Portrait", "DarkBG"]

plt.figure(figsize=(14, 8))

plot_idx = 1
for i, img_name in enumerate(image_order):
    for j, tname in enumerate(transform_order):
        plt.subplot(len(image_order), len(transform_order), plot_idx)
        plt.imshow(results[img_name][tname], cmap="gray", vmin=0, vmax=255)
        if i == 0:
            plt.title(tname)
        if j == 0:
            plt.ylabel(img_name)
        plt.axis("off")
        plot_idx += 1

plt.tight_layout()
plt.show()
