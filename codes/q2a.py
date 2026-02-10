import numpy as np
import cv2
import matplotlib.pyplot as plt

# ---- Load grayscale portrait (already 512x512) ----
img_path = "input/grayscale_img2.jpg"   # change to your filename
f = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

H, W = f.shape
if (H, W) != (512, 512):
    print(f"Warning: image is {H}x{W}, expected 512x512")

# Subsampling to 128x128-
# Step sizes: 512/128 = 4
step = 4
g = f[0:512:step, 0:512:step]   # picks every 4th pixel

print("Output size:", g.shape)  # should be (128, 128)

# ---- Display ----
plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.imshow(f, cmap="gray")
plt.title("Original (512×512)")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(g, cmap="gray")
plt.title("Subsampled (128×128)")
plt.axis("off")

plt.show()

# ---- Save ----
cv2.imwrite("output/portrait_subsampled_128.png", g)
print("Saved: output/portrait_subsampled_128.png")
