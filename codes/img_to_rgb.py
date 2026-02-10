import cv2
import os
import numpy as np

# Read image
img = cv2.imread("input/demo_img.jpg")

# Convert BGR to RGB
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Extract channels
R = img_rgb[:, :, 0]
G = img_rgb[:, :, 1]
B = img_rgb[:, :, 2]

# Apply weighted grayscale formula
gray = 0.299 * R + 0.587 * G + 0.114 * B

# Convert to uint8
gray = gray.astype(np.uint8)

# Save or display
cv2.imwrite("input/grayscale_img1_demo.jpg", gray)
output_path = os.path.join(os.getcwd(), "grayscale_img1_demo.jpg")
cv2.imshow("Grayscale", gray)
cv2.waitKey(0)
cv2.destroyAllWindows()



