import numpy as np
import cv2
import matplotlib.pyplot as plt
import os


# Load grayscale backlit image
img_path = "input/grayscale_img1.jpg"
f = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

f = f.astype(np.float32)
H, W = f.shape


out_dir = "output"
os.makedirs(out_dir, exist_ok=True)


# 1) Create background mask + inverse mask

T = np.percentile(f, 97)  # try 97/98/99 if needed
M_bg = (f >= T).astype(np.float32)   # 1 = bright background
M_inv = 1.0 - M_bg                   # 1 = foreground / non-bg


# 2) Background correction
# Replace background with a darker constant derived from foreground
fg_pixels = f[M_inv > 0.5]


c = np.mean(fg_pixels)
f_corr = f * M_inv + c * M_bg

# 3) Weighted addition to emphasize foreground
# g_w = f + w * (f_corr - f)

weights = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

contrast_scores = []
sat_scores = []
outputs = []

for w in weights:
    g = f + w * (f_corr - f)
    g = np.clip(g, 0, 255)

    # Contrast metric between masked fg and bg
    fg_mean = np.mean(g[M_inv > 0.5])
    bg_mean = np.mean(g[M_bg > 0.5])
    contrast = abs(fg_mean - bg_mean)

    # Saturation metric: fraction of pixels near 0 or 255
    sat = np.mean((g <= 1) | (g >= 254))

    contrast_scores.append(contrast)
    sat_scores.append(sat)
    outputs.append(g)

    # Clean filename: w=0.25 -> 025, w=1.25 -> 125
    w_tag = int(round(w * 100))
    cv2.imwrite(os.path.join(out_dir, f"q3a_weight_{w_tag:03d}.png"), g.astype(np.uint8))

# -----------------------------
# Display: f, mask, corrected
# -----------------------------
plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(f, cmap="gray")
plt.title("Original f")
plt.axis("off")

plt.subplot(2, 3, 2)
plt.imshow(M_bg, cmap="gray")
plt.title(f"Background mask (T={T:.1f})")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.imshow(f_corr, cmap="gray")
plt.title("Corrected f_corr")
plt.axis("off")

# Show 3 sample weights (must fit 2x3 grid)
show_ws = [0.5, 1.0, 2.0]
for idx, w in enumerate(show_ws):
    k = weights.index(w)
    plt.subplot(2, 3, 4 + idx)
    plt.imshow(outputs[k], cmap="gray")
    plt.title(f"g_w, w={w}")
    plt.axis("off")

plt.tight_layout()
plt.show()

# -----------------------------
# Plot contrast vs weight
# -----------------------------
plt.figure()
plt.plot(weights, contrast_scores, marker='o')
plt.xlabel("Weight w")
plt.ylabel("|mean_fg - mean_bg|")
plt.title("Foreground-Background Contrast vs Weight")
plt.grid(True)
plt.show()

plt.figure()
plt.plot(weights, sat_scores, marker='o')
plt.xlabel("Weight w")
plt.ylabel("Saturation fraction (near 0 or 255)")
plt.title("Saturation vs Weight")
plt.grid(True)
plt.show()

plt.imshow(M_inv, cmap="gray")
plt.title("Inverse Mask")
plt.axis("off")
plt.show()

cv2.imwrite("output/q3a_inverse_mask.png", (M_inv * 255).astype(np.uint8))

# -----------------------------
# Suggest best weight (ignore w=0 if you want enhancement)
# -----------------------------
best_idx = None
best_score = -1e9

for i, w in enumerate(weights):
    if w == 0.0:
        continue  # skip w=0 for "best enhancement"
    score = contrast_scores[i] - 200 * sat_scores[i]
    if score > best_score:
        best_score = score
        best_idx = i

print("Suggested best weight:", weights[best_idx])
print("Contrast:", contrast_scores[best_idx], "Saturation:", sat_scores[best_idx])
print(f"Saved outputs in folder: {out_dir}/")