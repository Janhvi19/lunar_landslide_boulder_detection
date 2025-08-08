import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import tifffile as tiff

# === File Paths ===
folder = os.path.join(os.path.dirname(__file__), '..', 'data')
raw_path = os.path.join(folder, 'raw.png')
slope_path = os.path.join(folder, 'slope.tif')
hillshade_path = os.path.join(folder, 'hillshade.tif')
aspect_path = os.path.join(folder, 'aspect.tif')
composite_path = os.path.join(folder, 'COMPOSITE2.png')
sim_thermal_path = os.path.join(folder, 'SIMULATED_LUNAR_SURFACE_TEMP2.png')

# === Load Inputs ===
raw = cv2.imread(raw_path, cv2.IMREAD_GRAYSCALE)
slope = tiff.imread(slope_path)
hillshade = tiff.imread(hillshade_path)
aspect = tiff.imread(aspect_path)
composite = cv2.imread(composite_path)
sim_thermal = cv2.imread(sim_thermal_path)

# === Normalize and Resize ===
def normalize(img):
    return cv2.normalize(img.astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)

height, width = raw.shape
slope = cv2.resize(normalize(slope), (width, height))
hillshade = cv2.resize(normalize(hillshade), (width, height))
aspect = cv2.resize(normalize(aspect), (width, height))

# === Enhance Raw Image (CLAHE + Blur) ===
clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
enhanced = clahe.apply(raw)
blurred = cv2.GaussianBlur(enhanced, (3, 3), 0)

# === Edge Detection ===
edges = cv2.Canny(blurred, 50, 150)
closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

# === Contour Detection (Boulder Candidate Filtering) ===
contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
boulder_mask = np.zeros_like(raw)

for cnt in contours:
    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)
    circularity = 4 * np.pi * area / (perimeter ** 2 + 1e-5)
    if 20 < area < 1500 and circularity > 0.5:
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            if slope[cy, cx] > 0.3 and hillshade[cy, cx] < 0.5:
                cv2.drawContours(boulder_mask, [cnt], -1, 255, -1)

# === Overlay Results ===
overlay = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
overlay[boulder_mask == 255] = [0, 255, 0]  # Green for boulders

# Save Outputs
out_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs')
cv2.imwrite(os.path.join(out_dir, 'boulder_mask.png'), boulder_mask)
cv2.imwrite(os.path.join(out_dir, 'boulder_overlay.png'), overlay)

# === Visualization ===
fig, axs = plt.subplots(2, 4, figsize=(18, 10))
axs[0, 0].imshow(raw, cmap='gray')
axs[0, 0].set_title("Raw Image")
axs[0, 1].imshow(slope, cmap='inferno')
axs[0, 1].set_title("Slope Map")
axs[0, 2].imshow(aspect, cmap='twilight')
axs[0, 2].set_title("Aspect Map")
axs[0, 3].imshow(hillshade, cmap='gray')
axs[0, 3].set_title("Hillshade")

axs[1, 0].imshow(composite[:, :, 1], cmap='hot')
axs[1, 0].set_title("Thermal from Composite (G)")
axs[1, 1].imshow(boulder_mask, cmap='gray')
axs[1, 1].set_title("Edges + Terrain Filter")
axs[1, 2].imshow(cv2.cvtColor(sim_thermal, cv2.COLOR_BGR2RGB))
axs[1, 2].set_title("Simulated Thermal (Color)")
axs[1, 3].imshow(overlay)
axs[1, 3].set_title("Detected Boulders")

for ax in axs.ravel():
    ax.axis('off')

plt.tight_layout()
plt.show()
