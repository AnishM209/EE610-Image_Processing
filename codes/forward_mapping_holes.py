import numpy as np
import cv2
import matplotlib.pyplot as plt

# -----------------------------
# Load grayscale image
# -----------------------------
img_path = "input/grayscale_img1.jpg"   # any grayscale image
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

img = img.astype(np.float32)
H, W = img.shape

# -----------------------------
# Forward mapping shift function
# -----------------------------
def shift_forward_mapping_with_mask(input_img, dx, dy):
    H, W = input_img.shape
    output = np.zeros((H, W), dtype=np.float32)
    written = np.zeros((H, W), dtype=np.uint8)  # 1 where pixel got assigned

    for y in range(H):
        for x in range(W):
            x_new = x + dx
            y_new = y + dy
            if 0 <= x_new < W and 0 <= y_new < H:
                output[int(y_new), int(x_new)] = input_img[y, x]
                written[int(y_new), int(x_new)] = 1

    return output, written


# -----------------------------
# Apply forward mapping
# -----------------------------
shifted_forward, mask = shift_forward_mapping_with_mask(img, 50, 30)

holes = np.sum(mask == 0)
print("Unassigned pixels (holes):", holes)


# -----------------------------
# Display results
# -----------------------------
plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.imshow(img, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(shifted_forward, cmap="gray")
plt.title("Forward Mapping Shift (50, 30)")
plt.axis("off")

plt.show()

# # Save output
# # -----------------------------
# cv2.imwrite(
#     "forward_mapping_shift.png",
#     np.clip(shifted_forward, 0, 255).astype(np.uint8)
# )
