import numpy as np
import cv2
import matplotlib.pyplot as plt
import os


# Load portrait grayscale image (512x512, uint8)
img_path = "input/grayscale_img2.jpg"   # <-- your portrait grayscale
f = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

if f is None:
    raise FileNotFoundError(f"Could not read image at: {img_path}")

f = f.astype(np.uint8)
H, W = f.shape
print("Image shape:", f.shape, "dtype:", f.dtype)


# Output directory 
out_dir = os.path.join("output", "q4_outputs")
os.makedirs(out_dir, exist_ok=True)
print("Saving into:", os.path.abspath(out_dir))

def safe_imwrite(path, img):
    ok = cv2.imwrite(path, img)
    if not ok:
        raise RuntimeError(f"Failed to write image: {path}")


# 1) Extract 8 bit-planes

planes = []
for k in range(8):
    pk = (f >> k) & 1
    plane = (pk * 255).astype(np.uint8)
    planes.append(plane)
    safe_imwrite(os.path.join(out_dir, f"plane_b{k}.png"), plane)

# Display all 8 planes
plt.figure(figsize=(12, 6))
for k in range(8):
    plt.subplot(2, 4, k + 1)
    plt.imshow(planes[k], cmap="gray")
    plt.title(f"Bit-plane b{k}")
    plt.axis("off")
plt.suptitle("8 Bit-Planes (b0=LSB ... b7=MSB)")
plt.tight_layout()
plt.show()

# 2) Reconstruction using MSBs

def recon_from_msbs(img_u8, n):
    shift = 8 - n
    return ((img_u8 >> shift) << shift).astype(np.uint8)

recon_1 = recon_from_msbs(f, 1)   # MSB only
recon_2 = recon_from_msbs(f, 2)   # 2 MSBs
recon_4 = recon_from_msbs(f, 4)   # 4 MSBs

safe_imwrite(os.path.join(out_dir, "recon_1MSB.png"), recon_1)
safe_imwrite(os.path.join(out_dir, "recon_2MSB.png"), recon_2)
safe_imwrite(os.path.join(out_dir, "recon_4MSB.png"), recon_4)

# Display original + reconstructions
plt.figure(figsize=(12, 4))

plt.subplot(1, 4, 1)
plt.imshow(f, cmap="gray")
plt.title("Original (8 bits)")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(recon_1, cmap="gray")
plt.title("Reconstruction: 1 MSB")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(recon_2, cmap="gray")
plt.title("Reconstruction: 2 MSBs")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(recon_4, cmap="gray")
plt.title("Reconstruction: 4 MSBs")
plt.axis("off")

plt.tight_layout()
plt.show()


# 3) Storage savings print
def storage_savings(n_bits):
    ratio = 8 / n_bits
    saving = 1 - (n_bits / 8)
    return ratio, saving

for n in [1, 2, 4]:
    ratio, saving = storage_savings(n)
    print(f"\nUsing top {n} bit-plane(s):")
    print(f"Compression ratio = {ratio:.2f}x")
    print(f"Storage saving = {saving*100:.1f}%")

print("\nSaved outputs in:", os.path.abspath(out_dir))
