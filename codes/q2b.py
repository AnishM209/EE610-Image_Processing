import numpy as np
import cv2
import matplotlib.pyplot as plt

#Load grayscale portrait (512x512)
img_path = "input/grayscale_img2.jpg"
f = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

# Quantization: 8-bit to 4-bit
# Levels = 16 (0 to 15)
q4 = f // 16                 # quantized values (0–15)
q4_display = q4 * 16         # rescale for visualization (0–240)

# ---- Display ----
plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.imshow(f, cmap="gray")
plt.title("Original (8-bit, 512×512)")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(q4_display, cmap="gray")
plt.title("Quantized to 4-bit (512×512)")
plt.axis("off")

plt.show()

# ---- Save ----
cv2.imwrite("output/portrait_quantized_4bit.png", q4_display)
