import numpy as np
import cv2
import matplotlib.pyplot as plt
import os


# Load dark background grayscale image

img_path = "input/grayscale_img1.jpg"   # <-- change to your file
f = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

f_u8 = f.copy()
f = f_u8.astype(np.float32)


# Histogram 
hist = np.zeros(256, dtype=np.int64)
vals = f_u8.flatten()
for v in vals:
    hist[v] += 1

N = vals.size
p = hist / N  # normalized histogram


# Manual Otsu threshold

omega = np.cumsum(p)                     # cumulative probability
mu = np.cumsum(p * np.arange(256))       # cumulative mean
mu_T = mu[-1]                             # total mean

# between-class variance: sigma_b^2(t) = (mu_T*omega - mu)^2 / (omega*(1-omega))
sigma_b2 = np.zeros(256, dtype=np.float64)
for t in range(256):
    if omega[t] > 1e-12 and omega[t] < 1 - 1e-12:
        sigma_b2[t] = ((mu_T * omega[t] - mu[t]) ** 2) / (omega[t] * (1 - omega[t]))
    else:
        sigma_b2[t] = 0.0

T = int(np.argmax(sigma_b2))  # Otsu threshold
A, B = 0, T

print(f"Otsu threshold chosen: T = {T}")
print(f"Chosen slicing range: A = {A}, B = {B}")

# Intensity-level slicing

mask_obj = (f_u8 >= A) & (f_u8 <= B)

# (i) Binary output
g_bin = np.zeros_like(f_u8, dtype=np.uint8)
g_bin[mask_obj] = 255

# (ii) Preserve background intensities
g_preserve = f_u8.copy()
g_preserve[mask_obj] = 255


# Save outputs

out_dir = "output/q4_outputs"
os.makedirs(out_dir, exist_ok=True)
cv2.imwrite(os.path.join(out_dir, "q4c_dark_original.png"), f_u8)


# Plot histogram with A marked

plt.figure()
plt.plot(np.arange(256), hist)
plt.axvline(A, linestyle="--", label=f"A=T={A}")
plt.axvline(B, linestyle="--", label=f"B={B}")
plt.xlabel("Intensity r")
plt.ylabel("Pixel count")
plt.title("Histogram with slicing range [A, B]")
plt.legend()
plt.grid(True)
plt.show()


# Display results

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(f_u8, cmap="gray")
plt.title("Original (dark background)")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(g_bin, cmap="gray")
plt.title("Intensity slicing (Binary)")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(g_preserve, cmap="gray")
plt.title("Intensity slicing (Preserve BG)")
plt.axis("off")

plt.tight_layout()
plt.show()

print(f"Saved outputs in: {out_dir}/")
