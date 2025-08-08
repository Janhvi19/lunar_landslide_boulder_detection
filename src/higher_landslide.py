import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import tifffile as tiff

# === STEP 0: File Paths ===
folder = os.path.join(os.path.dirname(__file__), '..', 'data')
raw_path = os.path.join(folder, 'raw.png')
hillshade_path = os.path.join(folder, 'hillshade.tif')
slope_path = os.path.join(folder, 'slope.tif')
aspect_path = os.path.join(folder, 'aspect.tif')
composite_path = os.path.join(folder, 'COMPOSITE2.png')
simulated_thermal_path = os.path.join(folder, 'SIMULATED_LUNAR_SURFACE_TEMP2.png')

# === STEP 1: Load Inputs ===
raw = cv2.imread(raw_path, cv2.IMREAD_GRAYSCALE)
hillshade = tiff.imread(hillshade_path)
slope = tiff.imread(slope_path)
aspect = tiff.imread(aspect_path)
composite = cv2.imread(composite_path)
sim_thermal = cv2.imread(simulated_thermal_path)

# === STEP 2: Extract from Composite ===
raw_composite = composite[:, :, 2]     # Red = Raw
thermal_composite = composite[:, :, 1] # Green = Thermal
slope_composite = composite[:, :, 0]   # Blue = Slope

# === STEP 3: Normalize and Resize All Maps ===
def normalize(img):
    return cv2.normalize(img.astype(np.float32), None, 0, 1, cv2.NORM_MINMAX)

target_shape = (raw.shape[1], raw.shape[0])

slope_n = cv2.resize(normalize(slope), target_shape)
aspect_n = cv2.resize(normalize(aspect), target_shape)
hillshade_n = cv2.resize(normalize(hillshade), target_shape)
thermal_n = cv2.resize(normalize(thermal_composite), target_shape)

# === STEP 4: Enhance Raw Image ===
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
enhanced = clahe.apply(raw)
blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

# === STEP 5: Canny Edge Detection + Dilation ===
edges = cv2.Canny(blurred, threshold1=30, threshold2=100)
dilated = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

# === STEP 6: Terrain Logic Mask ===
terrain_mask = ((slope_n > 0.5) & (hillshade_n < 0.4) & (thermal_n > 0.6)).astype(np.uint8) * 255

# === STEP 7: Combine Edges + Terrain Mask ===
combined_mask = cv2.bitwise_and(dilated, terrain_mask)

# === STEP 8: Contour Detection + Filtering ===
contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
landslide_mask = np.zeros_like(raw, dtype=np.uint8)

for cnt in contours:
    area = cv2.contourArea(cnt)
    if 50 < area < 3000:
        cv2.drawContours(landslide_mask, [cnt], -1, 255, -1)

# === STEP 9: Overlay on Raw Image ===
overlay = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
overlay[landslide_mask == 255] = [0, 0, 255]

# Save Outputs
out_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs')
cv2.imwrite(os.path.join(out_dir, 'landslide_mask.png'), landslide_mask)
cv2.imwrite(os.path.join(out_dir, 'landslide_overlay.png'), overlay)

# === STEP 10: Visualization ===
plt.figure(figsize=(18, 10))

plt.subplot(2, 4, 1)
plt.title("Raw Image")
plt.imshow(raw, cmap='gray')
plt.axis('off')

plt.subplot(2, 4, 2)
plt.title("Slope Map")
plt.imshow(slope_n, cmap='plasma')
plt.axis('off')

plt.subplot(2, 4, 3)
plt.title("Aspect Map")
plt.imshow(aspect_n, cmap='twilight')
plt.axis('off')

plt.subplot(2, 4, 4)
plt.title("Hillshade")
plt.imshow(hillshade_n, cmap='gray')
plt.axis('off')

plt.subplot(2, 4, 5)
plt.title("Thermal from Composite (G)")
plt.imshow(thermal_n, cmap='hot')
plt.axis('off')

plt.subplot(2, 4, 6)
plt.title("Edges + Terrain Mask")
plt.imshow(combined_mask, cmap='gray')
plt.axis('off')

plt.subplot(2, 4, 7)
plt.title("Simulated Thermal (Color)")
plt.imshow(cv2.cvtColor(sim_thermal, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.subplot(2, 4, 8)
plt.title("Detected Landslides")
plt.imshow(overlay)
plt.axis('off')

plt.tight_layout()
plt.show()
