"""
Shared core utilities for 3D OCT bacterial & fungal colony reconstruction:
  - Fast zero-copy DICOM & 2D B-scan loading
  - 2x-resolution speckle denoising & spectrometer roll-off / flare normalization
  - Shared surface extraction & robust lower-envelope 2D agar baseline fitting
  - Native-resolution (512 x 512 x 1024) 22-column CSV feature extraction
  - Sub-voxel watertight 3D mesh builders & adaptive Z-scale interactive HTML export
"""

import glob
import os
import re
import numpy as np
import pandas as pd
import pydicom
import pyvista as pv
import scipy.ndimage as sndi
import tifffile
from PIL import Image
from skimage.measure import label, marching_cubes, regionprops

pv.OFF_SCREEN = True

# =====================================================================
# PHYSICAL CALIBRATION & PIPELINE ROUTING CONSTANTS
# =====================================================================
SPACING_UM = (6.45, 4.30, 1.37)          # (dX, dY, dZ) in micrometers
SPACING_MM = (0.00645, 0.00430, 0.00137) # (dX, dY, dZ) in millimeters
NATIVE_SHAPE = (512, 512, 1024)          # (X, Y, Z) native OCT volume shape

# Axial crop removing upper DC artifact (0..35) and deep empty tail (652..1023)
Z_CROP_TOP = 36
Z_CROP_BOTTOM = 652

# Default 2x processing grid: 256 x 256 x 308 (12.90 x 8.60 x 2.74 um/voxel)
DEFAULT_XY_STEP = 2
DEFAULT_Z_STEP = 2

CSV_COLUMNS = [
    "colony_id",
    "area_pixels",
    "area_um2",
    "area_mm2",
    "centroid_X_px",
    "centroid_Y_px",
    "centroid_X_um",
    "centroid_Y_um",
    "centroid_X_mm",
    "centroid_Y_mm",
    "apex_X_px",
    "apex_Y_px",
    "apex_Z_px",
    "apex_X_um",
    "apex_Y_um",
    "apex_Z_depth_um",
    "apex_Z_elevation_um",
    "apex_X_mm",
    "apex_Y_mm",
    "apex_Z_depth_mm",
    "colony_height_um",
    "colony_height_mm",
]

MASTER_CSV_COLUMNS = ["species", "dish", "date", "dcm_file", "pipeline", "status"] + CSV_COLUMNS


def effective_spacing_um(
    xy_step: int = DEFAULT_XY_STEP,
    z_step: int = DEFAULT_Z_STEP,
    spacing_um: tuple[float, float, float] = SPACING_UM,
) -> tuple[float, float, float]:
    return (spacing_um[0] * xy_step, spacing_um[1] * xy_step, spacing_um[2] * z_step)


def parse_oct_path_meta(input_path: str) -> dict:
    """Extracts species, dish, date, and filename from .../Species/Dish/Date/file.dcm."""
    norm = os.path.normpath(os.path.abspath(input_path))
    parts = norm.split(os.sep)
    filename = parts[-1]
    stem = os.path.splitext(filename)[0]
    if len(parts) >= 4 and os.path.isfile(norm):
        species, dish, date = parts[-4], parts[-3], parts[-2]
    else:
        species, dish, date = "unknown", "unknown", "unknown"
    return {
        "species": species,
        "species_lower": species.lower(),
        "dish": dish,
        "date": date,
        "dcm_file": filename,
        "stem": stem,
        "folder": os.path.dirname(norm) if os.path.isfile(norm) else norm,
        "rel_label": f"{species}/{dish}/{date}/{filename}" if species != "unknown" else filename,
    }


def _natural_sort_key(s: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


# =====================================================================
# 1. DYNAMIC DICOM GEOMETRY, AUTO AGAR Z-BAND & FAST VOLUME LOADING
# =====================================================================
def _extract_dicom_spacing_um(ds) -> tuple[float, float, float]:
    """Reads (dX, dY, dZ) spacing in um from DICOM tags, falling back per-axis to SPACING_UM."""
    dx_um, dy_um, dz_um = SPACING_UM

    # Check standard top-level tags first, then Enhanced Multi-Frame PixelMeasuresSequence
    ps = getattr(ds, "PixelSpacing", None)
    st = getattr(ds, "SpacingBetweenSlices", None) or getattr(ds, "SliceThickness", None)
    sfg = getattr(ds, "SharedFunctionalGroupsSequence", None)
    if sfg and len(sfg) > 0:
        pm = getattr(sfg[0], "PixelMeasuresSequence", None)
        if pm and len(pm) > 0:
            if ps is None:
                ps = getattr(pm[0], "PixelSpacing", None)
            if st is None:
                st = getattr(pm[0], "SpacingBetweenSlices", None) or getattr(pm[0], "SliceThickness", None)

    try:
        if ps is not None and len(ps) >= 2:
            # In OCT B-scan DICOMs: Row = axial Z, Column = lateral Y (DICOM PixelSpacing is in mm)
            r_mm, c_mm = float(ps[0]), float(ps[1])
            if np.isfinite(r_mm) and r_mm > 0:
                dz_um = r_mm * 1000.0
            if np.isfinite(c_mm) and c_mm > 0:
                dy_um = c_mm * 1000.0
    except (TypeError, ValueError):
        pass

    try:
        if st is not None:
            s_mm = float(st)
            if np.isfinite(s_mm) and s_mm > 0:
                dx_um = s_mm * 1000.0
    except (TypeError, ValueError):
        pass

    return (float(dx_um), float(dy_um), float(dz_um))


def read_dicom_geometry(dcm_path: str) -> dict:
    """Reads native shape, bit depth, compression, and physical spacing from DICOM headers."""
    ds = pydicom.dcmread(dcm_path, stop_before_pixels=True)
    rows = int(getattr(ds, "Rows", NATIVE_SHAPE[2]))
    cols = int(getattr(ds, "Columns", NATIVE_SHAPE[1]))
    n_frames = int(getattr(ds, "NumberOfFrames", 1))
    bits = int(getattr(ds, "BitsAllocated", 16))
    ts = getattr(getattr(ds, "file_meta", None), "TransferSyntaxUID", None)
    is_compressed = bool(ts.is_compressed) if ts is not None else False
    spacing_um = _extract_dicom_spacing_um(ds)
    return {
        "n_frames": n_frames,
        "rows": rows,
        "cols": cols,
        "native_shape": (n_frames, cols, rows),  # (X, Y, Z)
        "bit_depth": bits,
        "is_compressed": is_compressed,
        "spacing_um": spacing_um,
    }


def auto_locate_z_band(sample_xz_y: np.ndarray, full_nz: int) -> tuple[int, int]:
    """
    Auto-locates the active [z_top, z_bottom] axial window containing the colony + agar
    surface from a coarse XY subsample of shape (X_sub, Z, Y_sub), stripping upper DC
    artifacts near z=0 and padding generously for IRLS roll-off estimation.
    """
    sub = sample_xz_y.astype(np.float32, copy=False)
    z_med = np.median(sub, axis=(0, 2))
    z_p98 = np.percentile(sub, 98, axis=(0, 2))
    z_exc = z_p98 - z_med

    # Detect contiguous upper DC/zero-delay reflection band right at z=0
    mid_lo, mid_hi = int(0.15 * full_nz), max(int(0.85 * full_nz), int(0.15 * full_nz) + 4)
    base_med = float(np.median(z_med[mid_lo:mid_hi]))
    mad_med = float(np.median(np.abs(z_med[mid_lo:mid_hi] - base_med))) + 50.0
    dc_lim = min(64, max(8, int(0.08 * full_nz)))
    dc_end = 0
    for z in range(dc_lim):
        if z_med[z] > base_med + 4.0 * mad_med or z_exc[z] > 35000.0:
            dc_end = z + 1
        elif z >= min(12, dc_lim) and dc_end == 0:
            break
    dc_floor = min(Z_CROP_TOP, max(4, int(0.036 * full_nz)))
    dc_cut = max(dc_floor, min(dc_lim, dc_end + 6))

    exc_raw = z_p98[dc_cut:] - np.minimum(z_med[dc_cut:], base_med)
    exc_sm = sndi.gaussian_filter1d(exc_raw, sigma=max(1.5, min(4.0, full_nz / 256.0)))
    if exc_sm.size == 0:
        return 0, full_nz
    pk = float(exc_sm.max())
    bg_exc = float(np.percentile(exc_sm, 35))
    mad_exc = float(np.median(np.abs(exc_sm[exc_sm <= np.percentile(exc_sm, 70)] - bg_exc))) + 100.0
    thr = max(bg_exc + 5.0 * mad_exc, bg_exc + 0.14 * max(pk - bg_exc, 1.0))
    act = np.where(exc_sm >= thr)[0]

    min_span = min(full_nz - dc_cut, Z_CROP_BOTTOM - Z_CROP_TOP)
    if len(act) == 0:
        return int(dc_cut), int(min(full_nz, dc_cut + min_span))

    a0 = dc_cut + int(act[0])
    a1 = dc_cut + int(act[-1])
    pad_top = max(min(220, int(0.22 * full_nz)), 32)
    pad_bot = max(min(180, int(0.18 * full_nz)), 32)
    z_top = max(dc_cut, a0 - pad_top)
    z_bot = min(full_nz, a1 + pad_bot)

    if z_bot - z_top < min_span:
        need = min_span - (z_bot - z_top)
        z_top = max(dc_cut, z_top - need // 3)
        z_bot = min(full_nz, z_top + min_span)
        if z_bot - z_top < min_span:
            z_top = max(dc_cut, z_bot - min_span)

    return int(z_top), int(z_bot)


def load_oct_volume_with_meta(
    input_path: str,
    xy_step: int = DEFAULT_XY_STEP,
    z_top: int | None = None,
    z_bottom: int | None = None,
    z_step: int = DEFAULT_Z_STEP,
) -> tuple[np.ndarray, dict]:
    """
    Loads an OCT volume from any DICOM (zero-copy memmap when uncompressed, pydicom fallback
    otherwise) or folder of 2D B-scans, dynamically reading shape & voxel spacing and
    auto-locating the active agar Z-band when z_top/z_bottom are omitted.
    Returns (vol_xyz, vol_info).
    """
    if os.path.isfile(input_path) and input_path.lower().endswith((".dcm", ".dicom")):
        geom = read_dicom_geometry(input_path)
        n_frames, rows, cols = geom["n_frames"], geom["rows"], geom["cols"]
        bytes_per_px = max(1, geom["bit_depth"] // 8)
        raw_bytes = n_frames * rows * cols * bytes_per_px
        file_size = os.path.getsize(input_path)

        if (not geom["is_compressed"]) and bytes_per_px in (1, 2) and n_frames > 1 and file_size >= raw_bytes:
            dtype = np.uint16 if bytes_per_px == 2 else np.uint8
            offset = file_size - raw_bytes
            mm = np.memmap(input_path, dtype=dtype, mode="r", offset=offset, shape=(n_frames, rows, cols))
            if z_top is None or z_bottom is None:
                sx = max(1, n_frames // 32)
                sy = max(1, cols // 32)
                az_top, az_bot = auto_locate_z_band(np.array(mm[::sx, :, ::sy]), rows)
                z_top = az_top if z_top is None else z_top
                z_bottom = az_bot if z_bottom is None else z_bottom
            z_top = int(np.clip(z_top, 0, max(0, rows - 2)))
            z_bottom = int(np.clip(z_bottom, z_top + 2, rows))
            vol = np.transpose(np.array(mm[::xy_step, z_top:z_bottom:z_step, ::xy_step]), (0, 2, 1))
            vol_info = {
                "bit_depth": geom["bit_depth"],
                "native_shape": (n_frames, cols, rows),
                "spacing_um": geom["spacing_um"],
                "z_top": z_top,
                "z_bottom": z_bottom,
                "xy_step": xy_step,
                "z_step": z_step,
            }
            return vol, vol_info

        ds = pydicom.dcmread(input_path)
        raw_vol = ds.pixel_array
        bit_depth = 16 if raw_vol.dtype == np.uint16 else 8
        # Normalize axis order to (X=frames, Y=cols, Z=rows)
        if raw_vol.ndim == 3:
            if raw_vol.shape == (n_frames, rows, cols):
                vol_full = np.transpose(raw_vol, (0, 2, 1))
            elif raw_vol.shape == (rows, cols, n_frames):
                vol_full = np.transpose(raw_vol, (2, 1, 0))
            else:
                vol_full = raw_vol
        else:
            vol_full = raw_vol[:, :, None]
        fx, fy, fz = vol_full.shape
        if z_top is None or z_bottom is None:
            sx, sy = max(1, fx // 32), max(1, fy // 32)
            sub_xzy = np.transpose(vol_full[::sx, ::sy, :], (0, 2, 1))
            az_top, az_bot = auto_locate_z_band(sub_xzy, fz)
            z_top = az_top if z_top is None else z_top
            z_bottom = az_bot if z_bottom is None else z_bottom
        z_top = int(np.clip(z_top, 0, max(0, fz - 2)))
        z_bottom = int(np.clip(z_bottom, z_top + 2, fz))
        vol = np.array(vol_full[::xy_step, ::xy_step, z_top:z_bottom:z_step])
        vol_info = {
            "bit_depth": bit_depth,
            "native_shape": (fx, fy, fz),
            "spacing_um": geom["spacing_um"],
            "z_top": z_top,
            "z_bottom": z_bottom,
            "xy_step": xy_step,
            "z_step": z_step,
        }
        return vol, vol_info

    files = []
    for pat in ("*.tif", "*.tiff", "*.jpg", "*.jpeg", "*.png"):
        files.extend(glob.glob(os.path.join(input_path, pat)))
    files = sorted(set(files), key=_natural_sort_key)
    if not files:
        raise FileNotFoundError(f"No DICOM or 2D B-scan images found at: {input_path}")

    first_ext = os.path.splitext(files[0])[1].lower()

    def _read_2d(fp: str) -> np.ndarray:
        if first_ext in (".tif", ".tiff"):
            img = tifffile.imread(fp)
            return img[..., 0] if img.ndim == 3 else img
        return np.array(Image.open(fp).convert("L"))

    first_img = _read_2d(files[0])
    full_nz, full_ny = first_img.shape[:2]
    full_nx = len(files)
    if z_top is None or z_bottom is None:
        sx = max(1, full_nx // 32)
        sy = max(1, full_ny // 32)
        sample = np.stack([_read_2d(f)[:, ::sy] for f in files[::sx]], axis=0)
        az_top, az_bot = auto_locate_z_band(sample, full_nz)
        z_top = az_top if z_top is None else z_top
        z_bottom = az_bot if z_bottom is None else z_bottom
    z_top = int(np.clip(z_top, 0, max(0, full_nz - 2)))
    z_bottom = int(np.clip(z_bottom, z_top + 2, full_nz))

    slices = [_read_2d(f)[z_top:z_bottom:z_step, ::xy_step] for f in files[::xy_step]]
    raw_vol = np.stack(slices, axis=0)
    bit_depth = 16 if raw_vol.dtype == np.uint16 else 8
    vol = np.transpose(raw_vol, (0, 2, 1))
    vol_info = {
        "bit_depth": bit_depth,
        "native_shape": (full_nx, full_ny, full_nz),
        "spacing_um": SPACING_UM,
        "z_top": z_top,
        "z_bottom": z_bottom,
        "xy_step": xy_step,
        "z_step": z_step,
    }
    return vol, vol_info


def load_oct_volume(
    input_path: str,
    xy_step: int = DEFAULT_XY_STEP,
    z_top: int | None = None,
    z_bottom: int | None = None,
    z_step: int = DEFAULT_Z_STEP,
) -> tuple[np.ndarray, int]:
    """Backward-compatible wrapper around load_oct_volume_with_meta returning (vol_xyz, bit_depth)."""
    vol, info = load_oct_volume_with_meta(
        input_path, xy_step=xy_step, z_top=z_top, z_bottom=z_bottom, z_step=z_step
    )
    return vol, info["bit_depth"]


# =====================================================================
# 2. FAST 2x SPECKLE DENOISING & OCT ARTIFACT NORMALIZATION
# =====================================================================
def _fast_axis_quantile(arr: np.ndarray, q: float, axis: int) -> np.ndarray:
    """O(N) quantile along a single axis via np.partition (3-4x faster than np.percentile)."""
    n = arr.shape[axis]
    k = int(np.clip(round(q * (n - 1)), 0, n - 1))
    part = np.partition(arr, k, axis=axis)
    return np.take(part, k, axis=axis)


def normalize_oct_volume(vol_crop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Denoises OCT speckle via separable 1D median filtering, removes horizontal B-scan
    saturation streaks, fits a monotone-concave degree-2 asymmetric IRLS spectrometer
    roll-off baseline on the true Z-median, and suppresses vertical A-scan blooming/flares.

    Returns (v_clean, z_score) with float32 dtype.
    """
    vd = vol_crop.astype(np.float32, copy=True)
    vd = sndi.median_filter(vd, size=(1, 1, 3))
    vd = sndi.median_filter(vd, size=(3, 1, 1))
    vd = sndi.median_filter(vd, size=(1, 3, 1))

    # 1. Suppress thin horizontal B-scan saturation streaks along Y without eroding flat agar
    row_p20 = _fast_axis_quantile(vd, 0.20, axis=1)[:, None, :]
    streak = np.maximum(0.0, row_p20 - sndi.minimum_filter1d(row_p20, size=5, axis=2))
    vc = np.maximum(0.0, vd - streak)

    # 2. Concave non-increasing degree-2 asymmetric IRLS baseline along Z
    nz = vc.shape[2]
    zn = np.linspace(-1.0, 1.0, nz)
    Az = np.stack([np.ones(nz), zn, zn ** 2], axis=1)
    Reg = np.diag([1e-6, 1e-3, 1.0])

    # Stride-2 XY sample has 16,384 A-scans/slice — identical median, 4x faster
    vc_sub = vc[::2, ::2, :]
    z_p50 = np.median(vc_sub, axis=(0, 1)).astype(np.float64)
    w = np.ones(nz, dtype=np.float64)
    w[:4] = 0.05
    c = np.array([float(np.median(z_p50)), 0.0, 0.0], dtype=np.float64)
    for _ in range(12):
        c = np.linalg.solve((Az.T * w) @ Az + Reg, (Az.T * w) @ z_p50)
        c[1] = min(c[1], 0.0)
        c[2] = min(c[2], 0.0)
        r = z_p50 - (Az @ c)
        mad_z = float(np.median(np.abs(r[w > 0.2]))) + 30.0 if np.sum(w > 0.2) > 10 else 250.0
        w = np.where((r >= -2.5 * mad_z) & (r <= 1.2 * mad_z), 1.0, np.where(r > 1.2 * mad_z, 0.001, 0.05))
        w[:4] *= 0.1
    mu_z = (Az @ c).astype(np.float32)

    z_mad_raw = np.median(np.abs(vc_sub - mu_z[None, None, :]), axis=(0, 1)).astype(np.float64) + 1.0
    w = np.ones(nz, dtype=np.float64)
    w[:4] = 0.05
    cm = np.array([float(np.median(z_mad_raw)), 0.0, 0.0], dtype=np.float64)
    for _ in range(10):
        cm = np.linalg.solve((Az.T * w) @ Az + Reg, (Az.T * w) @ z_mad_raw)
        r = z_mad_raw - (Az @ cm)
        mad_m = float(np.median(np.abs(r[w > 0.2]))) + 20.0 if np.sum(w > 0.2) > 10 else 150.0
        w = np.where((r >= -2.5 * mad_m) & (r <= 1.2 * mad_m), 1.0, np.where(r > 1.2 * mad_m, 0.001, 0.05))
    sig_z = np.maximum(400.0, Az @ cm).astype(np.float32)

    z_score = (vc - mu_z[None, None, :]) / sig_z[None, None, :]

    # 3. Remove single-frame B-scan horizontal spectrometer streaks (must be localized in BOTH X and Z
    #    so real flat agar — which persists across neighboring X frames — is 100% preserved)
    row_z35 = _fast_axis_quantile(z_score, 0.35, axis=1)
    row_ref = np.maximum(
        sndi.minimum_filter1d(row_z35, size=13, axis=1),
        sndi.median_filter(row_z35, size=(5, 1)),
    )
    frame_streak = np.maximum(0.0, row_z35 - row_ref - 0.25)
    z_score -= frame_streak[:, None, :]

    # 4. Remove vertical A-scan blooming columns & narrow specular flares relative to Y neighbors
    col_off = _fast_axis_quantile(z_score, 0.45, axis=2)
    z_score -= np.maximum(0.0, col_off)[:, :, None]
    col_p60 = _fast_axis_quantile(z_score, 0.60, axis=2)
    flare = np.maximum(0.0, col_p60 - sndi.median_filter(col_p60, size=(1, 17)) - 0.35)
    z_score -= flare[:, :, None]

    v_clean = np.maximum(0.0, z_score * float(np.median(sig_z)) + float(np.median(mu_z)))
    return v_clean.astype(np.float32), z_score.astype(np.float32)


# =====================================================================
# 3. SHARED PRIMARY SURFACE EXTRACTION & ROBUST AGAR ESTIMATION
# =====================================================================
def extract_primary_surface(
    z_score: np.ndarray,
    sigma: tuple[float, float, float] = (1.8, 1.8, 1.1),
    thresh: float = 2.02,
    min_vox: int = 75,
    gap_size: int = 6,
    max_thick: float = 105.0,
    peak_anchored: bool = True,
) -> dict:
    """
    Extracts the peak-anchored contiguous primary layer (immune to faint upper air-ghosts
    and lower secondary mirror ghosts), sharp colony-body bottom interface (`bot_z_body`),
    despiked top/bottom surfaces, thickness stats, and subsurface scattering ratio.
    """
    nx, ny, nz = z_score.shape
    zs_clip = np.clip(z_score, -3.0, 5.5)
    z_env = sndi.gaussian_filter(zs_clip, sigma=sigma)
    z_env[:, :, :4] = -10.0

    sig = z_env > thresh
    l3, n3 = sndi.label(sig)
    if n3 > 0:
        c3 = np.bincount(l3.ravel())
        c3[0] = 0
        sig = (c3 >= min_vox)[l3]

    hs = np.any(sig, axis=2)
    if not np.any(hs):
        nan2d = np.full((nx, ny), np.nan, dtype=np.float32)
        return {
            "z_env": z_env,
            "sig": sig,
            "sig_p": sig,
            "hs": hs,
            "top_z": nan2d,
            "bot_z": nan2d.copy(),
            "bot_z_body": nan2d.copy(),
            "tz_fill": np.full((nx, ny), nz * 0.5, dtype=np.float32),
            "thick": np.zeros((nx, ny), dtype=np.float32),
            "th_p10": 0.0,
            "th_p15": 0.0,
            "r_top": 0.0,
            "sub_ratio": 0.0,
            "h98_top_q": 0.0,
            "hmax_top_q": 0.0,
        }

    zg = np.arange(nz, dtype=np.float32)[None, None, :]

    z_pk = np.argmax(np.where(sig, z_env, -10.0), axis=2).astype(np.float32)
    pk_val = np.max(np.where(sig, z_env, -10.0), axis=2)

    if peak_anchored:
        # Reject upper air-ghosts separated from the main peak z_pk by a >=6-slice dark air gap
        dark_up = (~sig) & (zg < z_pk[:, :, None])
        gap_up = sndi.uniform_filter1d(dark_up.astype(np.float32), size=6, axis=2, mode="constant", cval=1.0) >= 0.99
        has_up_gap = np.any(gap_up, axis=2)
        last_up_gap = (nz - 1 - np.argmax(gap_up[:, :, ::-1], axis=2)).astype(np.float32)
        top_bound = np.where(has_up_gap, last_up_gap + 2.0, 0.0)
        ref_z = z_pk
    else:
        # Filamentous molds have real air gaps beneath aerial conidiophores — preserve top-most signal
        top_bound = np.zeros((nx, ny), dtype=np.float32)
        ref_z = np.where(hs, np.argmax(sig, axis=2), nz).astype(np.float32)

    # Walk downward from ref_z: stop above the first >=gap_size dark gap below ref_z
    dark_dn = (~sig) & (zg >= ref_z[:, :, None] + 2.0)
    gap_dn = sndi.uniform_filter1d(dark_dn.astype(np.float32), size=gap_size, axis=2, mode="constant", cval=1.0) >= 0.99
    first_dn_gap = np.where(np.any(gap_dn, axis=2), np.argmax(gap_dn, axis=2), nz).astype(np.float32)

    sig_p = (
        sig
        & hs[:, :, None]
        & (zg >= top_bound[:, :, None])
        & (zg <= np.minimum(first_dn_gap + 2.0, ref_z + max_thick)[:, :, None])
    )

    hs = np.any(sig_p, axis=2)
    top_z = np.where(hs, np.argmax(sig_p, axis=2), np.nan).astype(np.float32)
    bot_z = np.where(hs, nz - 1 - np.argmax(sig_p[:, :, ::-1], axis=2), np.nan).astype(np.float32)

    # Sharp colony-body bottom (`bot_z_body`) stops cleanly at z_body < 2.75 without subsurface agar tail
    z_body = sndi.gaussian_filter(np.clip(z_score, -3.0, 14.0), sigma=(1.6, 1.6, 0.75))
    z_body[:, :, :4] = -10.0
    sig_b = z_body > 2.75
    dark_b = (~sig_b) & (zg >= z_pk[:, :, None] + 2.0)
    gap_b = sndi.uniform_filter1d(dark_b.astype(np.float32), size=4, axis=2, mode="constant", cval=1.0) >= 0.99
    lim_b = np.where(np.any(gap_b, axis=2), np.argmax(gap_b, axis=2) + 1.0, nz).astype(np.float32)
    sig_body = sig_p & sig_b & (zg <= lim_b[:, :, None])
    hs_b = np.any(sig_body, axis=2)
    bot_z_body = np.where(hs_b, nz - 1 - np.argmax(sig_body[:, :, ::-1], axis=2), bot_z).astype(np.float32)

    tz_med_val = float(np.nanmedian(top_z))
    tz_fill = np.where(hs, top_z, tz_med_val)
    if peak_anchored:
        # Remove 1-3 px vertical specular needles on domes without shaving thin conidiophore stalks
        tz_med7 = sndi.median_filter(tz_fill, size=7)
        is_needle = hs & ((tz_med7 - tz_fill) >= 14.0)
        top_z = np.where(is_needle, tz_med7, top_z)
        tz_fill = np.where(hs, top_z, tz_med_val)

    thick = np.where(hs, np.maximum(1.0, bot_z - top_z + 1.0), 0.0).astype(np.float32)
    tv = thick[hs]
    th_p10 = float(np.percentile(tv, 10))
    th_p15 = float(np.percentile(tv, 15))
    r_top = float(np.percentile(np.abs(tz_fill[hs] - sndi.median_filter(tz_fill, size=15)[hs]), 80))

    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    tzi = np.clip(tz_fill.astype(int), 0, nz - 1)
    top_sc = max(
        float(np.median(z_score[ii, jj, np.clip(tzi + 2, 0, nz - 1)][hs])),
        float(np.median(z_score[ii, jj, np.clip(tzi + 4, 0, nz - 1)][hs])),
        0.1,
    )
    sub_sc = float(np.mean([
        float(np.median(z_score[ii, jj, np.clip(tzi + d, 0, nz - 1)][hs]))
        for d in (14, 22, 32)
    ]))
    sub_ratio = sub_sc / top_sc

    xx, yy = np.meshgrid(np.linspace(-1.0, 1.0, nx), np.linspace(-1.0, 1.0, ny), indexing="ij")
    A1 = np.stack([np.ones(nx * ny), xx.ravel(), yy.ravel()], axis=1)
    c_q = np.linalg.lstsq(A1[hs.ravel()], tz_fill.ravel()[hs.ravel()], rcond=None)[0]
    rq = tz_fill.ravel()[hs.ravel()] - (A1[hs.ravel()] @ c_q)
    h98_top_q = float(np.percentile(-rq, 98))
    hmax_top_q = float(np.max(-rq))

    return {
        "z_env": z_env,
        "sig": sig,
        "sig_p": sig_p,
        "hs": hs,
        "top_z": top_z,
        "bot_z": bot_z,
        "bot_z_body": bot_z_body,
        "tz_fill": tz_fill,
        "thick": thick,
        "th_p10": th_p10,
        "th_p15": th_p15,
        "r_top": r_top,
        "sub_ratio": sub_ratio,
        "h98_top_q": h98_top_q,
        "hmax_top_q": hmax_top_q,
    }


def fit_agar_surface(
    surf: dict,
    nz: int,
    use_bottom: bool = False,
    thin_bare: bool = True,
) -> tuple[np.ndarray, float]:
    """
    Fits a smooth 2D agar reference surface `agar_z(x, y)` via asymmetric IRLS:
      - use_bottom=True  (FULL_COLONY / MOLD_LAWN): degree-1 lower envelope on sharp bot_z_body.
      - use_bottom=False (THIN_AGAR / TURBID_SLAB): bounded degree-2 paraboloid when thin bare agar
        spans both axes cleanly, or slope-regularized degree-1 with thick-colony non-penetration.
    """
    hs = surf["hs"]
    top_z = surf["top_z"]
    bot_z = surf.get("bot_z_body", surf["bot_z"])
    tz_fill = surf["tz_fill"]
    thick = surf["thick"]
    th_p15 = surf["th_p15"]
    nx, ny = hs.shape

    if not np.any(hs):
        return np.full((nx, ny), nz * 0.5, dtype=np.float32), 2.0

    xx, yy = np.meshgrid(np.linspace(-1.0, 1.0, nx), np.linspace(-1.0, 1.0, ny), indexing="ij")
    A1 = np.stack([np.ones(nx * ny), xx.ravel(), yy.ravel()], axis=1)
    A2 = np.stack([np.ones(nx * ny), xx.ravel(), yy.ravel(), xx.ravel() ** 2, xx.ravel() * yy.ravel(), yy.ravel() ** 2], axis=1)

    if use_bottom:
        bz_med = float(np.nanmedian(bot_z))
        target = sndi.median_filter(np.where(hs, bot_z, bz_med), size=7).ravel()
        mv = hs.ravel()
        w = mv.astype(np.float64)
        R_m = np.diag([1e-6, 1e-3, 1e-3])
        c1 = np.array([bz_med, 0.0, 0.0], dtype=np.float64)
        mad = 2.0
        for _ in range(10):
            AtW = A1.T * w
            c1 = np.linalg.solve(AtW @ A1 + R_m, AtW @ target)
            r = target - (A1 @ c1)
            mad = float(np.median(np.abs(r[w > 0.2]))) + 0.8 if np.sum(w > 0.2) > 40 else 2.0
            w = np.where(mv, np.where((r >= -1.5 * mad) & (r <= 2.5 * mad), 1.0, np.where(r < -1.5 * mad, 0.002, 0.01)), 0.0)
        agar_z = (A1 @ c1).reshape((nx, ny)).astype(np.float32)
        return np.clip(agar_z, 4.0, nz - 2.0).astype(np.float32), mad

    if thin_bare:
        bare_lim = max(th_p15 + 5.0, 13.0)
        agar_cand = hs & (thick <= bare_lim) & (top_z >= 8.0)
        if np.sum(agar_cand) < max(300, int(nx * ny * 0.04)):
            agar_cand = hs
    else:
        agar_cand = hs

    cx = xx[agar_cand]
    cy = yy[agar_cand]
    sx_std = float(np.std(cx)) if len(cx) > 40 else 0.0
    sy_std = float(np.std(cy)) if len(cy) > 40 else 0.0
    use_quad = thin_bare and (min(sx_std, sy_std) >= 0.38) and (float(agar_cand.mean()) >= 0.22)

    tzf = tz_fill.ravel()
    mv = agar_cand.ravel()
    bx = np.linspace(0, nx, 5, dtype=int)
    by = np.linspace(0, ny, 5, dtype=int)
    bpts = []
    for a in range(4):
        for b in range(4):
            sv = agar_cand[bx[a]:bx[a + 1], by[b]:by[b + 1]]
            st = tz_fill[bx[a]:bx[a + 1], by[b]:by[b + 1]]
            if np.sum(sv) >= 30:
                bpts.append((
                    float(np.mean(xx[bx[a]:bx[a + 1], by[b]:by[b + 1]][sv])),
                    float(np.mean(yy[bx[a]:bx[a + 1], by[b]:by[b + 1]][sv])),
                    float(np.percentile(st[sv], 80)),
                ))

    mad = 1.5
    if use_quad:
        w = mv.astype(np.float64)
        if len(bpts) >= 5:
            ba = np.array(bpts)
            Ab = np.stack([np.ones(len(ba)), ba[:, 0], ba[:, 1]], axis=1)
            c_init = np.linalg.lstsq(Ab, ba[:, 2], rcond=None)[0]
            r0 = tzf - (A1 @ c_init)
            w = np.where(mv & (r0 >= -7.0) & (r0 <= 12.0), 1.0, 0.01 * mv)
        R2 = np.diag([1e-6, 1e-6, 1e-6, 400.0, 500.0, 500.0])
        c2 = np.zeros(6, dtype=np.float64)
        for _ in range(10):
            AtW = A2.T * w
            c2 = np.linalg.solve(AtW @ A2 + R2, AtW @ tzf)
            c2[3] = np.clip(c2[3], -8.0, 8.0)
            c2[4:] = np.clip(c2[4:], -4.0, 4.0)
            r = tzf - (A2 @ c2)
            mad = float(np.median(np.abs(r[w > 0.2]))) + 0.6 if np.sum(w > 0.2) > 40 else 1.5
            w = np.where(mv, np.where((r >= -1.2 * mad) & (r <= 2.5 * mad), 1.0, np.where(r < -1.2 * mad, 0.001, 0.01)), 0.0)
        agar_z = (A2 @ c2).reshape((nx, ny)).astype(np.float32)
    else:
        rx_reg = 1e-6 if sx_std >= 0.45 else max(1e-6, 1200.0 * (0.48 - sx_std))
        ry_reg = 1e-6 if sy_std >= 0.45 else max(1e-6, 1200.0 * (0.48 - sy_std))
        R1 = np.diag([1e-6, rx_reg, ry_reg])
        w = mv.astype(np.float64)
        if len(bpts) >= 5:
            ba = np.array(bpts)
            Ab = np.stack([np.ones(len(ba)), ba[:, 0], ba[:, 1]], axis=1)
            c_init = np.linalg.solve(Ab.T @ Ab + np.diag([1e-6, 0.1, 0.1]), Ab.T @ ba[:, 2])
            r0 = tzf - (A1 @ c_init)
            w = np.where(mv & (r0 >= -8.0) & (r0 <= 14.0), 1.0, 0.01 * mv)
        c1 = np.zeros(3, dtype=np.float64)
        for _ in range(10):
            AtW = A1.T * w
            c1 = np.linalg.solve(AtW @ A1 + R1, AtW @ tzf)
            r = tzf - (A1 @ c1)
            mad = float(np.median(np.abs(r[w > 0.2]))) + 0.7 if np.sum(w > 0.2) > 40 else 1.8
            pen = hs.ravel() & (thick.ravel() >= 32.0) & (r > 2.0)
            w = np.where(mv, np.where((r >= -1.2 * mad) & (r <= 2.5 * mad), 1.0, np.where(r < -1.2 * mad, 0.001, 0.01)), 0.0)
            w = np.where(pen, 2.5, w)
        agar_z = (A1 @ c1).reshape((nx, ny)).astype(np.float32)

    return np.clip(agar_z, 4.0, nz - 2.0).astype(np.float32), mad


def classify_colony_morphology(
    vol_crop: np.ndarray,
    z_score: np.ndarray | None = None,
) -> str:
    """
    Pure morphology-based router ('filaments' vs 'domes') independent of species folder name.
    Detects:
      1. Rough aerial mycelium / conidiophore forests (high local top-surface roughness).
      2. Sparse agar-anchored upright hyphal tufts (high boundary-to-area ratio + multi-tuft count).
      3. Flush star-shaped radial hyphae breaking a specular mirror.
    """
    nx, ny, nz = vol_crop.shape
    if z_score is None:
        _, z_score = normalize_oct_volume(vol_crop)

    s_un = extract_primary_surface(z_score, gap_size=10, peak_anchored=False)
    hs = s_un["hs"]
    if not np.any(hs):
        return "domes"

    rt = s_un["r_top"]
    h98 = s_un["h98_top_q"]
    hmax = s_un["hmax_top_q"]
    sat_frac = float(np.mean(np.max(vol_crop, axis=2) >= 54000))

    # Solid smooth full-FOV bacterial/yeast domes stay on Pipeline 1
    is_full_smooth = (
        (s_un["th_p10"] >= 28.0)
        and (h98 < 22.0)
        and (hmax < 30.0)
        and (rt < 3.5)
        and ((s_un["sub_ratio"] >= 0.62) or (s_un["sub_ratio"] >= 0.54 and sat_frac < 0.25) or (sat_frac >= 0.65))
    )
    if is_full_smooth:
        return "domes"

    # 1. Rough aerial mycelium / conidiophore forest
    if rt >= 3.5:
        return "filaments"

    agar_z, _ = fit_agar_surface(s_un, nz, use_bottom=False, thin_bare=True)
    z_fine = sndi.gaussian_filter(np.clip(z_score, -2.0, 8.0), sigma=(0.75, 0.75, 0.75))
    z_fine[:, :, :4] = 0.0
    z_fine = np.minimum(z_fine, sndi.median_filter(z_fine, size=(3, 1, 1)) + 0.85)
    zg = np.arange(nz, dtype=np.float32)[None, None, :]

    # 2. Agar-anchored sparse upright aerial tufts (rejects floating airborne dust on bare agar)
    band = (zg <= agar_z[:, :, None] - 5.0) & (zg >= agar_z[:, :, None] - 165.0)
    above = band & (z_fine > 2.3)
    anchor = (zg <= agar_z[:, :, None] - 3.0) & (zg >= agar_z[:, :, None] - 11.0)
    l3, n3 = sndi.label(above)
    if n3 > 0:
        counts = np.bincount(l3.ravel())
        anc_ids = np.unique(l3[anchor & above])
        anc_ids = anc_ids[anc_ids > 0]
        keep = np.zeros(n3 + 1, dtype=bool)
        keep[anc_ids] = counts[anc_ids] >= 20
        anc_mask = keep[l3]
        vox_anc = int(anc_mask.sum())
        proj_anc = np.any(anc_mask, axis=2)
        if vox_anc >= 10000 and np.sum(proj_anc) >= 40:
            er = sndi.binary_erosion(proj_anc, structure=np.ones((3, 3)))
            ef_anc = float(np.sum(proj_anc & (~er))) / float(np.sum(proj_anc))
            l2 = label(proj_anc)
            nc_anc = sum(1 for pr in regionprops(l2) if pr.area >= 6)
            if nc_anc >= 35 and ef_anc >= 0.55:
                return "filaments"

    # 3. Flush star-shaped radial hyphae breaking a bright specular mirror
    if sat_frac >= 0.20 and h98 <= 8.0:
        near_agar = (zg >= agar_z[:, :, None] - 4.0) & (zg <= agar_z[:, :, None] + 10.0)
        near_max = np.max(np.where(near_agar, vol_crop, 0), axis=2)
        p75_m = sndi.percentile_filter(near_max.astype(np.float32), 75, size=19)
        mb = sndi.binary_closing((p75_m >= 38000) & (near_max < 0.68 * p75_m), structure=np.ones((3, 3)))
        lm = label(mb)
        spid = 0
        for pr in regionprops(lm):
            r0, c0, r1, c1 = pr.bbox
            t2 = int(r0 <= 1) + int(c0 <= 1) + int(r1 >= nx - 1) + int(c1 >= ny - 1) >= 2
            if pr.area >= 150 and pr.solidity < 0.72 and not t2:
                spid += int(pr.area)
        if spid >= 5500:
            return "filaments"

    return "domes"


# =====================================================================
# 4. NATIVE-RESOLUTION 22-COLUMN CSV FEATURE EXTRACTION
# =====================================================================
def extract_colony_features(
    binary_mask: np.ndarray,
    agar_z: np.ndarray,
    xy_step: int = DEFAULT_XY_STEP,
    z_step: int = DEFAULT_Z_STEP,
    z_top: int = Z_CROP_TOP,
    full_z_voxels: int = NATIVE_SHAPE[2],
    spacing_um: tuple[float, float, float] = SPACING_UM,
    min_area_sub: int = 12,
) -> pd.DataFrame:
    """
    Extracts top-down (en-face) colony geometry in the exact 22-column schema
    of colony_top_down_features.csv, converting all pixel indices back to native
    512 x 512 x 1024 coordinates and measuring colony apex/height relative to
    the fitted agar surface (immune to dish tilt).
    """
    if binary_mask is None or not np.any(binary_mask):
        return pd.DataFrame(columns=CSV_COLUMNS)

    dx, dy, dz = spacing_um
    eff_dz = dz * z_step
    nz = binary_mask.shape[2]

    proj_xy = np.any(binary_mask > 0, axis=2)
    if not np.any(proj_xy):
        return pd.DataFrame(columns=CSV_COLUMNS)

    # Top-most and bottom-most occupied Z slice per (x, y) column
    top_z_mask = np.where(proj_xy, np.argmax(binary_mask > 0, axis=2), nz).astype(np.float32)
    bot_z_mask = np.where(proj_xy, nz - 1 - np.argmax(binary_mask[:, :, ::-1] > 0, axis=2), 0).astype(np.float32)
    # Physical elevation above local agar surface (or vertical span for subsurface roots)
    elev_above_agar = np.where(proj_xy, agar_z - top_z_mask, -1e6)
    span_z = np.where(proj_xy, bot_z_mask - top_z_mask + 1.0, 0.0)

    labeled_2d = label(proj_xy.astype(np.uint8), connectivity=2)
    props = [p for p in regionprops(labeled_2d) if p.area >= min_area_sub]
    if not props:
        props = regionprops(labeled_2d)
    props.sort(key=lambda p: p.area, reverse=True)

    records = []
    for cid, prop in enumerate(props, start=1):
        comp = labeled_2d == prop.label
        area_px_native = int(round(prop.area * (xy_step ** 2)))
        x_c_px = float(prop.centroid[0]) * xy_step
        y_c_px = float(prop.centroid[1]) * xy_step

        # Apex = highest elevation above local agar inside this colony
        comp_elev = np.where(comp, elev_above_agar, -1e6)
        max_elev = float(np.max(comp_elev))
        if max_elev > 0.5:
            apex_pts = comp & (comp_elev >= max_elev - 0.5)
            height_um = max_elev * eff_dz
        else:
            # Flush/subsurface colony: apex is the shallowest occupied point
            comp_top = np.where(comp, top_z_mask, 1e6)
            min_top = float(np.min(comp_top))
            apex_pts = comp & (comp_top <= min_top + 0.5)
            height_um = float(np.max(span_z[comp])) * eff_dz

        ax_idx, ay_idx = np.where(apex_pts)
        x_p_px = float(np.mean(ax_idx)) * xy_step
        y_p_px = float(np.mean(ay_idx)) * xy_step
        z_p_sub = float(np.mean(top_z_mask[ax_idx, ay_idx]))
        z_p_abs = int(np.clip(round(z_top + z_p_sub * z_step), 0, full_z_voxels - 1))

        area_um2 = area_px_native * dx * dy
        x_c_um = x_c_px * dx
        y_c_um = y_c_px * dy
        x_p_um = x_p_px * dx
        y_p_um = y_p_px * dy
        z_p_depth_um = z_p_abs * dz
        z_p_elev_um = (full_z_voxels - z_p_abs) * dz

        records.append({
            "colony_id": cid,
            "area_pixels": area_px_native,
            "area_um2": round(area_um2, 2),
            "area_mm2": round(area_um2 * 1e-6, 6),
            "centroid_X_px": round(x_c_px, 2),
            "centroid_Y_px": round(y_c_px, 2),
            "centroid_X_um": round(x_c_um, 2),
            "centroid_Y_um": round(y_c_um, 2),
            "centroid_X_mm": round(x_c_um * 1e-3, 5),
            "centroid_Y_mm": round(y_c_um * 1e-3, 5),
            "apex_X_px": round(x_p_px, 2),
            "apex_Y_px": round(y_p_px, 2),
            "apex_Z_px": z_p_abs,
            "apex_X_um": round(x_p_um, 2),
            "apex_Y_um": round(y_p_um, 2),
            "apex_Z_depth_um": round(z_p_depth_um, 2),
            "apex_Z_elevation_um": round(z_p_elev_um, 2),
            "apex_X_mm": round(x_p_um * 1e-3, 5),
            "apex_Y_mm": round(y_p_um * 1e-3, 5),
            "apex_Z_depth_mm": round(z_p_depth_um * 1e-3, 5),
            "colony_height_um": round(height_um, 2),
            "colony_height_mm": round(height_um * 1e-3, 5),
        })

    return pd.DataFrame(records, columns=CSV_COLUMNS)


# =====================================================================
# 5. SUB-VOXEL 3D MESH BUILDERS & INTERACTIVE HTML EXPORT
# =====================================================================
def _finalize_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    agar_z: np.ndarray,
    eff_spacing_um: tuple[float, float, float],
    smooth_iters: int = 4,
    max_faces: int = 180000,
) -> pv.PolyData:
    dx, dy, dz = eff_spacing_um
    vx = verts[:, 0] / dx
    vy = verts[:, 1] / dy
    az_v = sndi.map_coordinates(agar_z.astype(np.float32), [vx, vy], order=1, mode="nearest")
    verts[:, 2] = az_v * dz - verts[:, 2]
    # Flip triangle winding after Z inversion so surface normals point outward
    faces = faces[:, [0, 2, 1]]

    pv_faces = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces]).ravel()
    mesh = pv.PolyData(verts, pv_faces)
    if smooth_iters > 0 and mesh.n_points > 10:
        mesh = mesh.smooth_taubin(n_iter=smooth_iters, pass_band=0.1)
    if max_faces and mesh.n_cells > max_faces:
        reduction = max(0.05, min(0.85, 1.0 - max_faces / float(mesh.n_cells)))
        mesh = mesh.decimate(reduction)
    mesh = mesh.compute_normals(cell_normals=True, point_normals=True, auto_orient_normals=True)

    # Shift tiny smoothing undershoots (<6 um) to sit flush on Z=0; keep deep subsurface roots signed
    z_min = float(np.min(mesh.points[:, 2]))
    if z_min > -6.0:
        mesh.points[:, 2] -= z_min
    mesh["Elevation (um)"] = mesh.points[:, 2].copy()
    return mesh


def build_heightfield_solid_mesh(
    col_2d: np.ndarray,
    top_map: np.ndarray,
    bot_map: np.ndarray,
    agar_z: np.ndarray,
    nz: int,
    eff_spacing_um: tuple[float, float, float],
    smooth_iters: int = 5,
) -> pv.PolyData | None:
    """
    Builds a watertight, zero-staircase 3D mesh from continuous sub-voxel top & bottom
    height maps over a 2D colony footprint.
    """
    if not np.any(col_2d):
        return None

    # Enforce >= 1.25 voxel rim thickness so sub-voxel occupancy always reaches >= 0.5
    top_c = np.minimum(top_map, bot_map - 1.25).astype(np.float32)
    bot_c = bot_map.astype(np.float32)

    # Crop tightly in Z for speed
    z0 = max(0, int(np.floor(np.min(top_c[col_2d]))) - 2)
    z1 = min(nz, int(np.ceil(np.max(bot_c[col_2d]))) + 3)
    if z1 - z0 < 2:
        return None

    zg = np.arange(z0, z1, dtype=np.float32)[None, None, :]
    occ_top = np.clip(zg - top_c[:, :, None] + 0.5, 0.0, 1.0)
    occ_bot = np.clip(bot_c[:, :, None] - zg + 0.5, 0.0, 1.0)
    field = np.minimum(occ_top, occ_bot) * col_2d[:, :, None].astype(np.float32)
    padded = np.pad(field, pad_width=1, mode="constant", constant_values=0.0)

    verts, faces, _, _ = marching_cubes(padded, level=0.5, spacing=eff_spacing_um)
    verts -= np.array(eff_spacing_um, dtype=np.float64)
    verts[:, 2] += z0 * eff_spacing_um[2]
    return _finalize_mesh(verts, faces, agar_z, eff_spacing_um, smooth_iters=smooth_iters)


def build_isosurface_mesh(
    scalar_field: np.ndarray,
    agar_z: np.ndarray,
    eff_spacing_um: tuple[float, float, float],
    level: float = 1.9,
    smooth_iters: int = 3,
    max_faces: int = 180000,
) -> pv.PolyData | None:
    """
    Builds a high-resolution sub-voxel 3D isosurface mesh directly on a continuous
    denoised scalar field (ideal for delicate aerial hyphae and conidiophore forests).
    """
    if scalar_field is None or float(np.max(scalar_field)) <= level:
        return None

    z_active = np.any(scalar_field > level, axis=(0, 1))
    if not np.any(z_active):
        return None
    z_idx = np.where(z_active)[0]
    z0 = max(0, int(z_idx[0]) - 2)
    z1 = min(scalar_field.shape[2], int(z_idx[-1]) + 3)

    sub = scalar_field[:, :, z0:z1].astype(np.float32, copy=False)
    padded = np.pad(sub, pad_width=1, mode="constant", constant_values=0.0)
    verts, faces, _, _ = marching_cubes(padded, level=level, spacing=eff_spacing_um)
    verts -= np.array(eff_spacing_um, dtype=np.float64)
    verts[:, 2] += z0 * eff_spacing_um[2]
    return _finalize_mesh(verts, faces, agar_z, eff_spacing_um, smooth_iters=smooth_iters, max_faces=max_faces)


def build_bare_agar_mesh(
    vol_crop: np.ndarray,
    z_score: np.ndarray | None = None,
    xy_step: int = DEFAULT_XY_STEP,
    z_step: int = DEFAULT_Z_STEP,
    spacing_um: tuple[float, float, float] = SPACING_UM,
) -> pv.PolyData | None:
    """Builds a clean despiked 3D agar surface relief mesh for empty / bare-agar plates."""
    nx, ny, nz = vol_crop.shape
    if z_score is None:
        _, z_score = normalize_oct_volume(vol_crop)
    surf = extract_primary_surface(z_score)
    agar_z, _ = fit_agar_surface(surf, nz, use_bottom=False, thin_bare=True)

    tz_raw = np.where(surf["hs"], surf["top_z"], agar_z).astype(np.float32)
    tz_raw = np.clip(tz_raw, agar_z - 15.0, agar_z + 2.5)
    tz_med = sndi.median_filter(tz_raw, size=5, mode="nearest")
    tz_clean = np.where(np.abs(tz_raw - tz_med) > 3.0, tz_med, tz_raw)
    top_map = sndi.gaussian_filter(tz_clean, sigma=1.2).astype(np.float32)
    bot_map = np.maximum(top_map + 3.0, agar_z + 2.5).astype(np.float32)
    eff_spacing = effective_spacing_um(xy_step, z_step, spacing_um=spacing_um)
    return build_heightfield_solid_mesh(np.ones((nx, ny), dtype=bool), top_map, bot_map, agar_z, nz, eff_spacing, smooth_iters=4)


def compute_adaptive_zscale(mesh: pv.PolyData, min_scale: float = 1.2, max_scale: float = 4.0) -> float:
    """Computes visual Z exaggeration so flat biofilms look clear while tall domes stay natural."""
    b = mesh.bounds
    xy_span = max(b[1] - b[0], b[3] - b[2], 1.0)
    z_span = max(b[5] - b[4], 1.0)
    return float(np.round(np.clip(0.22 * (xy_span / z_span), min_scale, max_scale), 1))


def save_interactive_html(
    mesh: pv.PolyData,
    html_path: str,
    title: str = "Colony Elevation (um)",
    zscale: float | None = None,
    cmap: str = "viridis",
):
    """Exports a standalone Trame interactive 3D HTML with true um labels and clean Z-relief."""
    if zscale is None:
        zscale = compute_adaptive_zscale(mesh)

    plotter = pv.Plotter(off_screen=True, window_size=[1280, 960])
    plotter.add_mesh(
        mesh,
        scalars="Elevation (um)",
        cmap=cmap,
        smooth_shading=True,
        specular=0.25,
        scalar_bar_args={"title": title, "fmt": "%.0f"},
    )
    plotter.set_scale(zscale=zscale)
    plotter.show_grid(
        xtitle="X (um)",
        ytitle="Y (um)",
        ztitle=f"Height (um, {zscale:.1f}x)" if zscale > 1.05 else "Height (um)",
        n_xlabels=4,
        n_ylabels=4,
        n_zlabels=4,
        fmt="%.0f",
    )
    plotter.set_background("white")
    plotter.camera_position = "iso"

    if hasattr(plotter, "trame"):
        plotter.trame.export_html(html_path)
    else:
        plotter.export_html(html_path)
    plotter.close()
