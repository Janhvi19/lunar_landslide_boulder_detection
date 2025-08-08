# Lunar Landslide & Boulder Detection

This project detects **landslides** and **boulders** on the lunar surface using remote sensing data such as hillshade maps, slope maps, aspect maps, and thermal imaging.  
It combines **OpenCV-based edge detection**, **terrain filtering**, and **thermal analysis** to produce annotated overlays of detected features.

---

## Features
- **Boulder Detection**:
  - Edge detection + contour filtering
  - Filters based on circularity, slope, and hillshade
  - Outputs a binary mask and annotated overlay

- **Landslide Detection**:
  - Combines edge detection with terrain masks (slope, hillshade, thermal)
  - Contour filtering based on area
  - Outputs a binary mask and annotated overlay

---

## Directory Structure
```
data/         → Input images (TIFF, PNG)
src/          → Python scripts for detection
outputs/      → Generated masks and overlays
```

---

## Installation
```bash
git clone https://github.com/<your-username>/lunar_landslide_boulder_detection.git
cd lunar_landslide_boulder_detection
pip install -r requirements.txt
```

---

## Usage
1. Place all input images in the `data/` folder.
2. Update the file paths in `src/higher_boulder.py` and `src/higher_landslide.py` if needed (they default to relative `data/` paths).
3. Run the scripts:

```bash
python src/higher_boulder.py
python src/higher_landslide.py
```

---

## Input Data
You will need:
- Raw lunar surface grayscale image (`raw.png`)
- Hillshade map (`hillshade.tif`)
- Slope map (`slope.tif`)
- Aspect map (`aspect.tif`)
- Composite image (`COMPOSITE2.png`) → R=Raw, G=Thermal, B=Slope
- Simulated thermal image (`SIMULATED_LUNAR_SURFACE_TEMP2.png`)

---

## Output
The scripts will generate:
- **Boulder mask** (`boulder_mask.png`)
- **Boulder overlay** (`boulder_overlay.png`)
- **Landslide mask** (`landslide_mask.png`)
- **Landslide overlay** (`landslide_overlay.png`)

---

## Example Detection Results
| Feature      | Mask                  | Overlay                  |
|--------------|----------------------|--------------------------|
| Boulder      | ![](outputs/boulder_mask.png) | ![](outputs/boulder_overlay.png) |
| Landslide    | ![](outputs/landslide_mask.png) | ![](outputs/landslide_overlay.png) |

---

## License
MIT License
