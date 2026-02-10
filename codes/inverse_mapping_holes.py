import numpy as np
import cv2
import matplotlib.pyplot as plt

#Load image
img_path = "input/grayscale_img1.jpg"   # your grayscale backlit image
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

img = img.astype(np.float32)
H, W = img.shape

# Shift function (inverse mapping)
def shift_image_inverse(input_img, dx, dy):
    H, W = input_img.shape
    output = np.zeros((H, W), dtype=np.float32)  # black background
    written = np.zeros((H, W), dtype=np.uint8)  # 1 where pixel got assigned

    for y_out in range(H):
        for x_out in range(W):
            # Inverse mapping
            x_src = x_out - dx
            y_src = y_out - dy

            # Check bounds
            if 0 <= x_src < W and 0 <= y_src < H:
                output[y_out, x_out] = input_img[int(y_src), int(x_src)]
                written[int(y_src), int(x_src)] = 1

    return output, written


# Apply shifts as given

shift2, mask2 = shift_image_inverse(img, dx=50, dy=30)

holes1 = np.sum(mask2 == 0)
print("Unassigned pixels (holes) in shift2:", holes1)   

plt.figure(figsize=(12,4))

plt.subplot(1,2,1)
plt.imshow(img, cmap="gray")
plt.title("Original Backlit Image")
plt.axis("off")


plt.subplot(1,2,2)
plt.imshow(shift2, cmap="gray")
plt.title("Shifted (50,30)")
plt.axis("off")

plt.show()