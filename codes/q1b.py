import numpy as np
import cv2
import matplotlib.pyplot as plt

# Load grayscale images (allowed) 
f1_path = "grayscale_img3.jpg"      # f1: object + background
f2_path = "grayscale_img3_bg_only.jpg"  # f2: background only

f1 = cv2.imread(f1_path, cv2.IMREAD_GRAYSCALE)
f2 = cv2.imread(f2_path, cv2.IMREAD_GRAYSCALE)

# Compute g(x,y) = |f1 - f2|
f1_float = f1.astype(np.float32)
f2_float = f2.astype(np.float32)

g = np.abs(f1_float - f2_float)
g_u8 = np.clip(g, 0, 255).astype(np.uint8) # Mapping it to (0,255) and converting to int

# Display the resulting image
plt.figure()
plt.imshow(g_u8, cmap="gray", vmin=0, vmax=255)
plt.title("g(x,y) = |f1 - f2| (Foreground Isolated)")
plt.axis("off")

plt.show()

#Save result
cv2.imwrite("f1-f2.png", g_u8)
print("|f1 - f2|.png")
