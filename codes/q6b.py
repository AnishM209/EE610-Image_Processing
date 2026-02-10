import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

# -----------------------------
# Load grayscale dark background image
# -----------------------------
img_path = "input/grayscale_img3.jpg"
f = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

f = f.astype(np.float32)
M, N = f.shape
L = 256

out_dir = "output/q6_outputs"
os.makedirs(out_dir, exist_ok=True)

cv2.imwrite(os.path.join(out_dir, "original.png"), f.astype(np.uint8))

# (i) Histogram + PDF
hist = np.zeros(L)
for v in f.flatten():
    hist[int(v)] += 1
pdf = hist / (M * N)


# (ii) CDF + thresholds

cdf = np.cumsum(pdf)

r_dark = np.searchsorted(cdf, 0.30)
r_mid  = np.searchsorted(cdf, 0.70)

# SAFEGUARD: enforce minimum separation
if r_mid <= r_dark:
    r_mid = r_dark + 10

print("Adaptive thresholds:")
print("r_dark =", r_dark, ", r_mid =", r_mid)
# (iii) Adaptive transform

g = np.zeros_like(f)

for i in range(M):
    for j in range(N):
        r = f[i, j]

        # Dark → log
        if r <= r_dark:
            g[i, j] = np.log(1 + r)

        # Mid-tones → linear
        elif r_dark < r <= r_mid:
            g[i, j] = r

        # Bright → bounded inverse-log
        else:
            g[i, j] = np.log(1 + r_mid) + (r - r_mid) / (L - r_mid)

# -----------------------------
# (iv) Rescale safely
# -----------------------------
g_min, g_max = g.min(), g.max()
if g_max > g_min:
    g = (g - g_min) * 255.0 / (g_max - g_min)
else:
    g = np.zeros_like(g)

g = g.astype(np.uint8)

cv2.imwrite(os.path.join(out_dir, "adaptive_enhanced.png"), g)
# -----------------------------
# (v) Display
# -----------------------------
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(f.astype(np.uint8), cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.plot(np.arange(L), pdf)
plt.title("Histogram (Original)")
plt.grid(True)
plt.savefig(os.path.join(out_dir, "hist_original.png"), dpi=200)
plt.close()


plt.subplot(2, 2, 3)
plt.imshow(g, cmap="gray")
plt.title("Adaptive Enhanced Image")
plt.axis("off")

hist_g = np.zeros(L)
for v in g.flatten():
    hist_g[int(v)] += 1
hist_g /= g.size

plt.subplot(2, 2, 4)
plt.plot(np.arange(L), hist_g)
plt.title("Histogram (Enhanced)")
plt.grid(True)
plt.savefig(os.path.join(out_dir, "hist_enhanced.png"), dpi=200)
plt.close()


plt.tight_layout()
plt.savefig(os.path.join(out_dir, "adaptive_panel.png"), dpi=200)
plt.show()

print("Saved outputs in:", out_dir)
