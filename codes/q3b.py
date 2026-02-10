import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

# Helpers
def to_u8(img_float):
    """Clip [0,255] and convert to uint8 for saving."""
    return np.clip(img_float, 0, 255).astype(np.uint8)

def save_gray(path, img_float_or_u8):
    """Save grayscale image reliably."""
    if img_float_or_u8.dtype != np.uint8:
        img_u8 = to_u8(img_float_or_u8)
    else:
        img_u8 = img_float_or_u8
    cv2.imwrite(path, img_u8)

def save_mask(path, mask01):
    """mask01 is 0/1 float or bool -> save as 0/255 png."""
    cv2.imwrite(path, (mask01 * 255).astype(np.uint8))


# Load grayscale backlit image
img_path = "input/grayscale_img1.jpg"   # <-- change to your file
f_u8 = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
if f_u8 is None:
    raise FileNotFoundError(f"Could not read image: {img_path}")

f = f_u8.astype(np.float32)
H, W = f.shape


# Output folder-
out_dir = "output_q3a_steps"
os.makedirs(out_dir, exist_ok=True)

# STEP 0: Save original
save_gray(os.path.join(out_dir, "step0_original_f.png"), f_u8)

# STEP 1: Background mask + inverse mask
T = np.percentile(f, 98)  # adjust 97/98/99 if needed
M_bg = (f >= T).astype(np.float32)     # bright region = 1
M_inv = 1.0 - M_bg                     # inverse mask

save_mask(os.path.join(out_dir, f"step1_bg_mask_T{int(T)}.png"), M_bg)
save_mask(os.path.join(out_dir, f"step2_inv_mask_T{int(T)}.png"), M_inv)

# STEP 2: Background correction
# f_corr = f*M_inv + c*M_bg
fg_pixels = f[M_inv > 0.5]

c = float(np.mean(fg_pixels))  # scalar
f_corr = f * M_inv + c * M_bg

save_gray(os.path.join(out_dir, f"step3_corrected_f_corr_c{int(round(c))}.png"), f_corr)


# STEP 3: Difference image (visual cue)
# diff = |f_corr - f|
diff = np.abs(f_corr - f)
save_gray(os.path.join(out_dir, "step4_diff_abs_fcorr_minus_f.png"), diff)

# STEP 4: Weighted addition results
# g_w = clip( f + w*(f_corr - f) )
weights = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]

contrast_scores = []
sat_scores = []
outputs = []

for w in weights:
    g = f + w * (f_corr - f)
    g = np.clip(g, 0, 255)

    # Contrast: |mean_fg - mean_bg|
    fg_mean = float(np.mean(g[M_inv > 0.5]))
    bg_mean = float(np.mean(g[M_bg > 0.5]))
    contrast = abs(fg_mean - bg_mean)

    # Saturation fraction
    sat = float(np.mean((g <= 1) | (g >= 254)))

    contrast_scores.append(contrast)
    sat_scores.append(sat)
    outputs.append(g)

    # Save each weighted image
    w_tag = int(round(w * 100))  # 0.25 -> 25
    save_gray(os.path.join(out_dir, f"step5_weighted_g_w{w_tag:03d}.png"), g)

# STEP 5: Save plots (visual cues for justification)
plt.figure()
plt.plot(weights, contrast_scores, marker='o')
plt.xlabel("Weight w")
plt.ylabel("|mean_fg - mean_bg|")
plt.title("Contrast vs Weight")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "plot_contrast_vs_weight.png"), dpi=200)
plt.close()

plt.figure()
plt.plot(weights, sat_scores, marker='o')
plt.xlabel("Weight w")
plt.ylabel("Saturation fraction (<=1 or >=254)")
plt.title("Saturation vs Weight")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "plot_saturation_vs_weight.png"), dpi=200)
plt.close()


# STEP 6: Choose best weight (skip w=0 to enforce enhancement)
# score = contrast - 200*saturation
best_idx = None
best_score = -1e9

for i, w in enumerate(weights):
    if w == 0.0:
        continue
    score = contrast_scores[i] - 200.0 * sat_scores[i]
    if score > best_score:
        best_score = score
        best_idx = i

best_w = weights[best_idx]
print("Suggested best weight:", best_w)
print("Contrast:", contrast_scores[best_idx], "Saturation:", sat_scores[best_idx])
print("Saved all steps in:", out_dir)

# Save "best" image separately for report
best_img = outputs[best_idx]
save_gray(os.path.join(out_dir, f"best_weight_w{int(best_w*100):03d}.png"), best_img)



# (Original, Mask, InvMask, Corrected, Diff, Best)
# Convert masks to displayable uint8
M_bg_u8  = (M_bg * 255).astype(np.uint8)
M_inv_u8 = (M_inv * 255).astype(np.uint8)

# Resize masks to match if needed (should already match)
panels = [
    f_u8,
    M_bg_u8,
    M_inv_u8,
    to_u8(f_corr),
    to_u8(diff),
    to_u8(best_img)
]

# Create montage: 2 rows x 3 cols
row1 = np.hstack(panels[0:3])
row2 = np.hstack(panels[3:6])
montage = np.vstack([row1, row2])

cv2.imwrite(os.path.join(out_dir, "montage_key_steps.png"), montage)
