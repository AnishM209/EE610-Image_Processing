import numpy as np
import cv2
import matplotlib.pyplot as plt


img_path = "input/grayscale_img2.jpg"   
f = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE) # Reading the image

# Convert to float for processing
f = f.astype(np.float32)           #Converting to float32

# Given values of sigma and K
sigma = 25.0 
K = [5, 10, 20, 50, 100]

snr_values = []  # To store SNR values

# Optional: reproducibility
np.random.seed(0)


# SNR computation function
def compute_snr(f_img, avg_img):
    numerator = np.sum(f_img ** 2)
    denominator = np.sum((f_img - avg_img) ** 2)
    return 10 * np.log10(numerator / denominator)


# Main loop
for i in K:
    f_plus_noise = np.zeros_like(f, dtype=np.float32)

    for j in range(i):
        noise = np.random.normal(0, sigma, f.shape).astype(np.float32)
        noisy_img = f + noise
        f_plus_noise += noisy_img

    # Averaged image
    avg = f_plus_noise / i

    # Compute SNR
    snr = compute_snr(f, avg)
    snr_values.append(snr)

    # Save averaged image
    out_img = np.clip(avg, 0, 255).astype(np.uint8)
    cv2.imwrite(f"output/q1_a_portrait_avg_K{i}.png", out_img)

    print(f"K = {i:3d}, SNR = {snr:.2f} dB")


# Plot SNR vs K
plt.figure()
plt.plot(K, snr_values, marker='o')
plt.xlabel("K (Number of Averaged Images)")
plt.ylabel("SNR (dB)")
plt.title("SNR vs K for Gaussian Noise Averaging (σ = 25)")
plt.grid(True)
plt.show()
