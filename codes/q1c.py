import numpy as np
import cv2
import matplotlib.pyplot as plt

#Read portrait image
img_path = "grayscale_img2.jpg"   
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

img = img.astype(np.float32)
H, W = img.shape

#Scaling function (Inverse Mapping + Nearest Neighbour interpolation)
def scale_image_nn_inverse(input_img, scale):
    in_h, in_w = input_img.shape
    out_h = int(in_h * scale)
    out_w = int(in_w * scale)

    output = np.zeros((out_h, out_w), dtype=np.float32)

    for y_out in range(out_h):
        for x_out in range(out_w):

            # Inverse mapping
            y_src = y_out / scale
            x_src = x_out / scale

            # Nearest neighbor
            y_nn = int(round(y_src))
            x_nn = int(round(x_src))

            # Boundary check
            if 0 <= y_nn < in_h and 0 <= x_nn < in_w:
                output[y_out, x_out] = input_img[y_nn, x_nn]

    return output

# Downscale and Upscale
downscaled = scale_image_nn_inverse(img, 0.5)   # 256x256
upscaled   = scale_image_nn_inverse(img, 2.0)   # 1024x1024


plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(img, cmap="gray")
plt.title("Original (512×512)")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(downscaled, cmap="gray")
plt.title("Downscaled ×0.5 (256×256)")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(upscaled, cmap="gray")
plt.title("Upscaled ×2.0 (1024×1024)")
plt.axis("off")

plt.show()

# Save outputs
cv2.imwrite("portrait_downscale_0.5.png", np.clip(downscaled,0,255).astype(np.uint8))
cv2.imwrite("portrait_upscale_2.0.png", np.clip(upscaled,0,255).astype(np.uint8))
