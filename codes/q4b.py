import numpy as np
import cv2
import matplotlib.pyplot as plt
import os


# Load backlit grayscale image
img_path = "input/grayscale_img1.jpg"   # change if needed
f = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

f = f.astype(np.float32)


# Compute r_min and r_max

r_min = np.min(f)
r_max = np.max(f)

print("Dynamic range BEFORE enhancement:")
print("r_min =", r_min, ", r_max =", r_max)
print("Range =", r_max - r_min)


# Contrast Stretching
# s = (r - r_min)/(r_max - r_min) * 255

s = (f - r_min) * 255.0 / (r_max - r_min)
s = np.clip(s, 0, 255)


# Dynamic range after

s_min = np.min(s)
s_max = np.max(s)

print("\nDynamic range AFTER enhancement:")
print("s_min =", s_min, ", s_max =", s_max)
print("Range =", s_max - s_min)


# Save enhanced image

os.makedirs("q4_outputs", exist_ok=True)
cv2.imwrite("output/q4_outputs/q4b_backlit_contrast_stretched.png", s.astype(np.uint8))

# Plot transformation function

r_vals = np.linspace(r_min, r_max, 256)
T_vals = (r_vals - r_min) * 255.0 / (r_max - r_min)

plt.figure()
plt.plot(r_vals, T_vals)
plt.xlabel("Input intensity r")
plt.ylabel("Output intensity s")
plt.title("Contrast Stretching Transformation Function")
plt.grid(True)
plt.show()


# Display images

plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.imshow(f, cmap="gray")
plt.title("Original Backlit Image")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(s, cmap="gray")
plt.title("Contrast Stretched Image")
plt.axis("off")

plt.show()
