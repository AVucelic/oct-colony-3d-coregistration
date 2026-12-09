# OCT 3D Colony Reconstruction & RGB Co-Registration

Automated pipeline for 3D reconstruction, morphological feature extraction, and RGB co-registration of microbial colonies (bacteria, yeasts, and filamentous molds) imaged with Optical Coherence Tomography (OCT) and paired OptiDerm RGB photography.

## Modules

- **`main.py`** — Main entry point and batch orchestrator. Walks OCT `.dcm` volumes, routes each scan automatically to the dome or filament pipeline from 3D morphology, exports per-scan `.html` + `.csv`, and aggregates `all_colonies_features.csv`.
- **`oct_core.py`** — Shared core utilities: dynamic DICOM shape/spacing reader, auto-located agar Z-band cropping, speckle denoising & spectrometer roll-off normalization, asymmetric IRLS agar baseline fitting, species-free dome vs. filament morphology classifier, 22-column physical feature extraction, sub-voxel Marching Cubes meshing, bare-agar surface meshing, and PyVista/Trame HTML export.
- **`pipeline_domes.py`** — Specialized pipeline for smooth/wrinkled domes, micro-colonies, streaks, and biofilms (specular chimney inpainting, crown despiking, heightfield solid meshing).
- **`pipeline_filaments.py`** — Specialized pipeline for aerial/branching filamentous molds and flush radial hyphae (unanchored top-surface tracking, agar-anchored 3D hysteresis, continuous isosurface meshing).
- **`coregister_rgb.py`** — Standalone OCT-to-RGB co-registration: detects circular/elliptical Petri dish edges (centered, shifted, half-dish, and two-halves frames), masks rim walls/glare/ink, runs coarse-to-fine FFT masked ZNCC across 0–360° rotations and local scale refinement, maps 2D centroids and 3D apexes into RGB pixels, and exports CSVs + 3-panel `_coreg_rgb.png` overlays.

## Requirements

Python 3.10+ with:
- `numpy`, `scipy`, `pandas`, `pydicom`, `scikit-image`, `pyvista`, `trame`, `matplotlib`, `pillow`, `tifffile`

Example setup:
```powershell
python -m venv oct_env
oct_env\Scripts\pip install numpy scipy pandas pydicom scikit-image pyvista trame matplotlib pillow tifffile
```

## Expected Folder Structure

```text
<ProjectRoot>/
├── OCT/
│   └── <Species>/<PetriDish>/<YYYYMMDD>/
│       └── DICOM-YYYYMMDD-HHMMSS.dcm   (or <species>-YYYYMMDD-HHMMSS.dcm)
├── RGB/
│   └── white/<Species>/<PetriDish>/<YYYYMMDD>/
│       └── optiderm_HHMMSS_<dish>_rgb.png
└── Python_Scripts/
    ├── main.py
    ├── oct_core.py
    ├── pipeline_domes.py
    ├── pipeline_filaments.py
    └── coregister_rgb.py
```

## Usage

Run all commands from the `Python_Scripts` folder:

### 1. 3D Reconstruction & Morphological Feature Extraction (`main.py`)

```powershell
# Process all .dcm volumes under ..\OCT (writes per-scan .html & .csv + all_colonies_features.csv)
oct_env\Scripts\python.exe main.py

# Process a single .dcm file (or folder of 2D B-scans)
oct_env\Scripts\python.exe main.py "..\OCT\Afla\Afla_5\20250522\DICOM-20250522-145042.dcm"

# Process a custom OCT directory
oct_env\Scripts\python.exe main.py --oct-root "D:\Data\OCT"

# Keep existing outputs intact by adding a suffix (e.g., <stem>_v2.html & <stem>_v2.csv)
oct_env\Scripts\python.exe main.py --suffix _v2

# Force a specific pipeline (default: auto) or skip HTML export
oct_env\Scripts\python.exe main.py --pipeline filaments
oct_env\Scripts\python.exe main.py --no-html

# Run synthetic unit self-checks
oct_env\Scripts\python.exe main.py --self-check
```

### 2. OCT-to-RGB Co-Registration (`coregister_rgb.py`)

Run `main.py` first so each scan's `<stem>.csv` exists.

```powershell
# Co-register all paired OCT + RGB scans (writes CSVs + 3-panel _coreg_rgb.png overlays)
oct_env\Scripts\python.exe coregister_rgb.py

# Co-register a single OCT scan
oct_env\Scripts\python.exe coregister_rgb.py "..\OCT\Spyo\Spyo_1\20250227\DICOM-20250227-165514.dcm"

# Use custom OCT and RGB folders
oct_env\Scripts\python.exe coregister_rgb.py --oct-root "D:\Data\OCT" --rgb-root "D:\Data\RGB\white"

# Re-render overlay PNGs only from an existing oct_rgb_coregistration.csv
oct_env\Scripts\python.exe coregister_rgb.py --png-only

# Run synthetic transform & recovery self-check
oct_env\Scripts\python.exe coregister_rgb.py --self-check
```

## Outputs

- **Per OCT scan folder**:
  - `<stem>.html` — Interactive 3D PyVista/Trame viewer (true µm axes, adaptive Z-scaling).
  - `<stem>.csv` — 22-column physical feature table (area, height, 2D centroid, 3D apex in px/µm/mm).
  - `<stem>_coreg_rgb.csv` — Colony features augmented with mapped RGB pixel coordinates and match confidence.
  - `<stem>_coreg_rgb.png` — 3-panel overlay (full dish + detected dish edges + OCT FOV box, 1 mm zoomed RGB, OCT contours/centroids/apexes).
- **At OCT root**:
  - `all_colonies_features.csv` — Combined 3D feature table across all scans.
  - `oct_rgb_coregistration.csv` — Per-scan transform summary (scale, rotation, FOV corners, ZNCC score, confidence).
  - `all_colonies_coregistered_rgb.csv` — Combined mapped colony table across all co-registered scans.
