"""
Standalone OCT-to-RGB Co-Registration Pipeline (Zero Changes to 3D / Noise Pipelines).

Matches each segmented 3D OCT En-Face colony footprint/elevation/texture map
(physical FOV 3302.4 x 2201.6 um) onto its paired full-dish OptiDerm RGB image
(1800 x 1224 px) across arbitrary translation and 0-360 deg rotation using
auto-calibrated Petri dish pixel scale (~37 um/px for 55 mm Petri dishes) and
coarse-to-fine FFT masked Zero-Mean Normalized Cross-Correlation (ZNCC).

Outputs:
  - <oct_root>/oct_rgb_coregistration.csv        Scan-level transforms, 4 FOV corners, scores, confidence (all 75 scans)
  - <oct_root>/all_colonies_coregistered_rgb.csv All detected colonies with OCT + mapped RGB pixel coordinates
  - <scan_folder>/<dcm_stem>_coreg_rgb.csv       Per-scan colony table with mapped RGB centroid & apex coordinates
  - <scan_folder>/<dcm_stem>_coreg_rgb.png       3-panel co-registration overlay (full dish + zoom + OCT contours/apexes)

Usage:
  python coregister_rgb.py                  # Run full batch co-registration (CSVs + PNGs)
  python coregister_rgb.py --png-only       # Render PNG overlays from existing oct_rgb_coregistration.csv
  python coregister_rgb.py <path_to_dcm>    # Co-register one OCT scan against its matching RGB image
  python coregister_rgb.py --self-check     # Run synthetic transform & recovery unit check
"""

import argparse
import concurrent.futures as cf
import glob
import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon
import numpy as np
import pandas as pd
from PIL import Image
import scipy.ndimage as sndi
from scipy.signal import fftconvolve
from skimage.transform import resize, rotate

import oct_core as oc
import pipeline_domes as pdome
import pipeline_filaments as pfil

# Physical OCT En-Face FOV (512 * 6.45 um along X, 512 * 4.30 um along Y)
OCT_FOV_X_UM = oc.NATIVE_SHAPE[0] * oc.SPACING_UM[0]  # 3302.4 um (template row axis)
OCT_FOV_Y_UM = oc.NATIVE_SHAPE[1] * oc.SPACING_UM[1]  # 2201.6 um (template col axis)

# Standard 55 mm Petri dish inner agar diameter (~52 mm) across the inner specular rim arc
PETRI_INNER_AGAR_MM = 52.0
FALLBACK_UM_PER_PX = 37.0

SCAN_SUMMARY_COLUMNS = [
    "species",
    "dish",
    "date",
    "dcm_file",
    "rgb_file",
    "status",
    "confidence",
    "scale_um_per_px",
    "rotation_deg",
    "oct_center_rgb_x_px",
    "oct_center_rgb_y_px",
    "fov_corner0_x",
    "fov_corner0_y",
    "fov_corner1_x",
    "fov_corner1_y",
    "fov_corner2_x",
    "fov_corner2_y",
    "fov_corner3_x",
    "fov_corner3_y",
    "match_score",
    "second_best_score",
    "score_margin",
    "n_ambiguous_candidates",
    "n_colonies",
]

COLONY_COREG_EXTRA_COLS = [
    "rgb_file",
    "coreg_status",
    "coreg_confidence",
    "coreg_score",
    "scale_um_per_px",
    "rotation_deg",
    "centroid_rgb_x_px",
    "centroid_rgb_y_px",
    "apex_rgb_x_px",
    "apex_rgb_y_px",
]


# =====================================================================
# 1. RGB PAIRING & AUTO-CALIBRATION FROM PETRI DISH RIM
# =====================================================================
def build_rgb_index(rgb_root: str) -> dict[tuple[str, str, str], str]:
    """Maps (species_lower, dish_lower, date_lower) -> RGB PNG path."""
    index: dict[tuple[str, str, str], str] = {}
    for rp in sorted(glob.glob(os.path.join(rgb_root, "**", "*.png"), recursive=True)):
        parts = os.path.normpath(os.path.abspath(rp)).split(os.sep)
        if len(parts) >= 4:
            key = (parts[-4].lower(), parts[-3].lower(), parts[-2].lower())
            index.setdefault(key, rp)
    return index


def calibrate_rgb_um_per_px(rgb_paths: list[str], inner_agar_mm: float = PETRI_INNER_AGAR_MM) -> float:
    """
    Auto-calibrates the fixed OptiDerm camera pixel scale (um/px) from the median
    horizontal inner specular rim arc span across centered Petri dish RGB images.
    """
    spans = []
    for rp in rgb_paths:
        if "covered" in os.path.basename(rp).lower():
            continue
        with Image.open(rp) as im:
            arr = np.asarray(im, dtype=np.float32)
        mid = arr[450:770].mean(axis=(0, 2))
        left_arc = 50 + int(np.argmax(mid[50:350]))
        right_arc = 1450 + int(np.argmax(mid[1450:1750]))
        span = right_arc - left_arc
        if 1250 <= span <= 1620:
            spans.append(span)
    if not spans:
        return FALLBACK_UM_PER_PX
    return round((inner_agar_mm * 1000.0) / float(np.median(spans)), 2)


# =====================================================================
# 2. COORDINATE TRANSFORMATION (OCT um -> RGB px)
# =====================================================================
def oct_um_to_rgb_px(
    x_um: float | np.ndarray,
    y_um: float | np.ndarray,
    cx_rgb: float,
    cy_rgb: float,
    rotation_deg: float,
    um_per_px: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Maps OCT physical (X_um, Y_um) coordinates into RGB image (x_col_px, y_row_px)
    matching skimage.transform.rotate(template, rotation_deg, resize=True) exactly:
      - Template row axis = OCT X (0..3302.4 um), col axis = OCT Y (0..2201.6 um)
      - Positive rotation_deg rotates counter-clockwise in screen (x right, y down) coordinates.
    """
    u = (np.asarray(y_um, dtype=np.float64) - 0.5 * OCT_FOV_Y_UM) / um_per_px
    v = (np.asarray(x_um, dtype=np.float64) - 0.5 * OCT_FOV_X_UM) / um_per_px
    rad = np.deg2rad(rotation_deg)
    c, s = np.cos(rad), np.sin(rad)
    rgb_x = cx_rgb + (u * c + v * s)
    rgb_y = cy_rgb + (-u * s + v * c)
    return rgb_x, rgb_y


def oct_fov_corners_rgb(cx_rgb: float, cy_rgb: float, rotation_deg: float, um_per_px: float) -> np.ndarray:
    """Returns the 4 corners [(x0,y0), (x1,y1), (x2,y2), (x3,y3)] of the OCT FOV in RGB pixels."""
    xs = np.array([0.0, 0.0, OCT_FOV_X_UM, OCT_FOV_X_UM])
    ys = np.array([0.0, OCT_FOV_Y_UM, OCT_FOV_Y_UM, 0.0])
    rx, ry = oct_um_to_rgb_px(xs, ys, cx_rgb, cy_rgb, rotation_deg, um_per_px)
    return np.column_stack([rx, ry])


# =====================================================================
# 3. GENERALIZED PETRI DISH EDGE DETECTION & RGB AGAR EXTRACTION
# =====================================================================
def detect_petri_dishes(rgb: np.ndarray, max_dishes: int = 3) -> list[dict]:
    """
    Detects circular/elliptical Petri dish rim edges in OptiDerm RGB photos, handling
    centered single dishes, shifted dishes, half-dishes, and two halves of adjacent dishes.
    Returns a list of dicts with center (cx, cy), inner agar radii (rx_inner, ry_inner),
    outer wall radii (rx_outer, ry_outer), visible area fraction, and scale band.
    """
    H, W = rgb.shape[:2]
    gray = rgb.astype(np.float32).mean(axis=2)
    s = 4
    gs = sndi.zoom(gray, 1.0 / s, order=1)
    Hs, Ws = gs.shape
    gsm = sndi.gaussian_filter(gs, sigma=1.1)
    gx = sndi.sobel(gsm, axis=1)
    gy = sndi.sobel(gsm, axis=0)
    mag = np.hypot(gx, gy)

    thr = max(12.0, float(np.percentile(mag, 86)))
    ey, ex = np.where(mag > thr)
    if len(ex) < 50:
        return []
    m = mag[ey, ex]
    ux = gx[ey, ex] / m
    uy = gy[ey, ex] / m
    w = np.clip(m / 40.0, 0.2, 2.0).astype(np.float32)

    dark_s = sndi.binary_closing(gs < 38.0, structure=np.ones((3, 3)))
    pad_x, pad_y = 220, 140
    ah, aw = Hs + 2 * pad_y, Ws + 2 * pad_x

    # Standard 55 mm scale (~690-800 px radius) and narrower/compressed scale (~480-630 px)
    bands = [
        ("std", (174, 182, 190, 198), 160, 212),
        ("sml", (124, 134, 144, 154), 108, 170),
    ]

    best_dishes: list[dict] = []
    best_qual = -1.0
    thetas = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    cos_t, sin_t = np.cos(thetas), np.sin(thetas)
    h_mask = np.abs(cos_t) > 0.70
    v_mask = np.abs(sin_t) > 0.70
    yg, xg = np.mgrid[0:Hs:3, 0:Ws:3]

    for bname, r_votes, rmin_s, rmax_s in bands:
        acc = np.zeros((ah, aw), dtype=np.float32)
        for r in r_votes:
            for sign in (-1.0, 1.0):
                cx = np.rint(ex + sign * r * ux).astype(np.int32) + pad_x
                cy = np.rint(ey + sign * r * uy).astype(np.int32) + pad_y
                ok = (cx >= 0) & (cx < aw) & (cy >= 0) & (cy < ah)
                np.add.at(acc, (cy[ok], cx[ok]), w[ok])

        acc_sm = sndi.gaussian_filter(acc, sigma=3.5)
        peak0 = float(acc_sm.max())
        if peak0 <= 0.0:
            continue

        min_sep = int(1.80 * rmin_s)
        work = acc_sm.copy()
        cands = []
        for _ in range(max_dishes + 3):
            py, px = np.unravel_index(np.argmax(work), work.shape)
            val = float(work[py, px])
            if val < 0.22 * peak0:
                break
            cx_f = float((px - pad_x) * s)
            cy_f = float((py - pad_y) * s)
            yy, xx = np.ogrid[:ah, :aw]
            work[(yy - py) ** 2 + (xx - px) ** 2 <= min_sep ** 2] = 0.0
            cands.append((val, cx_f, cy_f))

        radii_s = np.arange(rmin_s, rmax_s, 1, dtype=np.float32)
        dishes = []
        for val, cx, cy in cands:
            cxs, cys = cx / s, cy / s
            rad_prof = np.zeros(len(radii_s), dtype=np.float32)
            rad_cnt = np.zeros(len(radii_s), dtype=np.float32)
            for ri, r in enumerate(radii_s):
                xr = np.rint(cxs + r * cos_t).astype(np.int32)
                yr = np.rint(cys + r * sin_t).astype(np.int32)
                ok = (xr >= 1) & (xr < Ws - 1) & (yr >= 1) & (yr < Hs - 1)
                if np.any(ok):
                    g_rad = np.abs(gx[yr[ok], xr[ok]] * cos_t[ok] + gy[yr[ok], xr[ok]] * sin_t[ok])
                    rad_prof[ri] = float(np.mean(g_rad))
                    rad_cnt[ri] = float(np.sum(ok))
            if rad_cnt.max() < 25:
                continue
            prof_sm = sndi.gaussian_filter1d(rad_prof, sigma=1.5)
            pk = float(prof_sm.max())
            if pk < 14.0:
                continue
            above = np.where(prof_sm >= 0.42 * pk)[0]
            r_in_s = float(radii_s[above[0]]) if len(above) else float(r_votes[0])
            r_out_s = max(float(radii_s[above[-1]]) if len(above) else float(r_votes[-1]), r_in_s + 14.0)

            # Reject candidates whose interior contains dark background / inter-dish seam
            inside = ((xg - cxs) ** 2 + (yg - cys) ** 2) <= ((r_in_s - 6.0) ** 2)
            if np.sum(inside) < 60:
                continue
            if float(np.mean(dark_s[::3, ::3][inside])) > 0.04 or float(np.median(gs[::3, ::3][inside])) < 42.0:
                continue

            # Independently refine horizontal & vertical radii for slight pushbroom ellipticity
            def _axis_r(amask: np.ndarray, r_def: float) -> tuple[float, float]:
                p = np.zeros(len(radii_s), dtype=np.float32)
                cnt = 0
                for ri, r in enumerate(radii_s):
                    xr = np.rint(cxs + r * cos_t[amask]).astype(np.int32)
                    yr = np.rint(cys + r * sin_t[amask]).astype(np.int32)
                    ok = (xr >= 1) & (xr < Ws - 1) & (yr >= 1) & (yr < Hs - 1)
                    if np.sum(ok) >= 12:
                        cnt = max(cnt, int(np.sum(ok)))
                        g_rad = np.abs(gx[yr[ok], xr[ok]] * cos_t[amask][ok] + gy[yr[ok], xr[ok]] * sin_t[amask][ok])
                        p[ri] = float(np.mean(g_rad))
                if cnt < 12 or p.max() < 12.0:
                    return r_def, r_def + (r_out_s - r_in_s)
                ps = sndi.gaussian_filter1d(p, sigma=1.5)
                ab = np.where(ps >= 0.42 * ps.max())[0]
                return float(radii_s[ab[0]]), max(float(radii_s[ab[-1]]), float(radii_s[ab[0]]) + 14.0)

            rx_in_s, rx_out_s = _axis_r(h_mask, r_in_s)
            ry_in_s, ry_out_s = _axis_r(v_mask, r_in_s)
            if not (0.68 <= rx_in_s / max(ry_in_s, 1.0) <= 1.35):
                rx_in_s = ry_in_s = r_in_s
                rx_out_s = ry_out_s = r_out_s

            area_frac = float(np.mean(((xg - cxs) / max(rx_in_s, 1.0)) ** 2 + ((yg - cys) / max(ry_in_s, 1.0)) ** 2 <= 1.0))
            dishes.append({
                "cx": round(cx, 1), "cy": round(cy, 1),
                "rx_inner": round(rx_in_s * s, 1), "ry_inner": round(ry_in_s * s, 1),
                "rx_outer": round(rx_out_s * s, 1), "ry_outer": round(ry_out_s * s, 1),
                "score": round(val, 1), "pk_grad": round(pk, 1),
                "area_frac": round(area_frac, 3), "band": bname,
            })

        dishes.sort(key=lambda d: d["score"], reverse=True)
        kept = []
        for d in dishes:
            if all(np.hypot(d["cx"] - k["cx"], d["cy"] - k["cy"]) >= 0.90 * (d["rx_inner"] + k["rx_inner"]) for k in kept):
                kept.append(d)
        kept = kept[:max_dishes]

        qual = sum(d["pk_grad"] * min(0.8, d["area_frac"] + 0.15) for d in kept)
        if bname == "std":
            qual *= 1.08
        if qual > best_qual:
            best_qual = qual
            best_dishes = kept

    best_dishes.sort(key=lambda d: d["area_frac"], reverse=True)
    return best_dishes


def build_rgb_agar_features(
    rgb: np.ndarray,
    is_covered: bool = False,
    dishes: list[dict] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Builds background-subtracted colony contrast (`fg`), boundary gradient (`edge`),
    and a strict interior agar mask (`valid`) using detected Petri dish boundaries
    (handling centered, shifted, half-dish, and two-halves frames) while excluding
    dark exterior background, plastic rim walls, specular rim arcs, and marker ink.
    """
    H, W = rgb.shape[:2]
    gray = rgb.astype(np.float32).mean(axis=2)

    dark_bg = gray < 34.0
    ext = sndi.binary_closing(dark_bg, structure=np.ones((9, 9)))

    if dishes is None:
        dishes = detect_petri_dishes(rgb)

    if dishes:
        yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
        dish_interior = np.zeros((H, W), dtype=bool)
        rim_margin = 26.0
        for d in dishes:
            rx = max(d["rx_inner"] - rim_margin, 40.0)
            ry = max(d["ry_inner"] - rim_margin, 40.0)
            dish_interior |= (((xx - d["cx"]) / rx) ** 2 + ((yy - d["cy"]) / ry) ** 2) <= 1.0
        # Exclude any residual dark background or bright glare bleeding past the inner rim margin
        near_rim = dish_interior & (~sndi.binary_erosion(dish_interior, iterations=45))
        rim_glare = (gray > 152.0) & near_rim
        valid = dish_interior & (~sndi.binary_dilation(ext, iterations=40)) & (~sndi.binary_dilation(rim_glare, iterations=22))
    else:
        # Fallback for rimless synthetic self-check frames
        near_wall = sndi.binary_dilation(ext, iterations=185)
        rim_glare = (gray > 148.0) & near_wall
        valid = ~(sndi.binary_dilation(ext, iterations=132) | sndi.binary_dilation(rim_glare, iterations=38))

    valid[:18, :] = valid[-18:, :] = valid[:, :18] = valid[:, -18:] = False

    # Large-scale normalized background subtraction preserves both tiny dots and broad 5-15 mm biofilms
    valid_f = valid.astype(np.float32)
    w_bg = sndi.gaussian_filter(valid_f, sigma=90.0)
    bg = sndi.gaussian_filter(np.where(valid, gray, 0.0), sigma=90.0) / np.maximum(w_bg, 1e-4)
    diff = np.where(valid, gray - bg, 0.0)

    # Suppress dark purple/black marker ink on dish lids/bottoms
    is_ink = valid & (diff < -14.0)
    valid &= ~sndi.binary_dilation(is_ink, iterations=10)
    fg = np.where(valid, np.clip(diff, -6.0, 85.0), 0.0).astype(np.float32)

    fg_sm = sndi.gaussian_filter(fg, sigma=1.4)
    edge = np.where(valid, np.hypot(sndi.sobel(fg_sm, axis=1), sndi.sobel(fg_sm, axis=0)), 0.0).astype(np.float32)
    return fg, edge, valid


# =====================================================================
# 4. OCT TEMPLATE CONSTRUCTION & COARSE-TO-FINE FFT MASKED ZNCC
# =====================================================================
def make_oct_template(
    mask_3d: np.ndarray,
    agar_z: np.ndarray,
    vol_crop: np.ndarray,
    um_per_px: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Constructs isotropic OCT En-Face intensity/height template + edge template at `um_per_px`.
    Uses height + silhouette for localized colonies/streaks and height + OCT MIP texture for
    full-FOV biofilms/mold lawns (>=85% FOV coverage).
    """
    proj = np.any(mask_3d > 0, axis=2)
    nz = mask_3d.shape[2]
    top_z = np.where(proj, np.argmax(mask_3d > 0, axis=2), nz).astype(np.float32)
    h_um = np.where(proj, np.maximum(0.0, agar_z - top_z) * (oc.SPACING_UM[2] * oc.DEFAULT_Z_STEP), 0.0)
    h_scale = float(np.percentile(h_um[proj], 98)) if np.any(proj) else 1.0
    h_norm = np.clip(h_um / max(h_scale, 1.0), 0.0, 1.0)

    cov = float(proj.mean())
    if cov >= 0.85:
        # Full-FOV colony/biofilm: blend surface relief with normalized OCT en-face scatter texture
        mip = np.max(np.where(mask_3d > 0, vol_crop, 0), axis=2).astype(np.float32)
        p5, p95 = np.percentile(mip[proj], [5, 95])
        mip_norm = np.clip((mip - p5) / max(p95 - p5, 1.0), 0.0, 1.0)
        shape_2d = (0.55 * h_norm + 0.45 * mip_norm).astype(np.float32)
    else:
        shape_2d = np.where(proj, 0.45 + 0.55 * h_norm, 0.0).astype(np.float32)

    th = max(12, int(round(OCT_FOV_X_UM / um_per_px)))
    tw = max(12, int(round(OCT_FOV_Y_UM / um_per_px)))
    tmpl = resize(shape_2d, (th, tw), order=1, preserve_range=True, anti_aliasing=True).astype(np.float32)
    sm = sndi.gaussian_filter(tmpl, sigma=1.0)
    tedge = np.hypot(sndi.sobel(sm, axis=1), sndi.sobel(sm, axis=0)).astype(np.float32)
    return tmpl, tedge


def masked_zncc_map(img: np.ndarray, valid: np.ndarray, tmpl: np.ndarray, tmask: np.ndarray) -> np.ndarray:
    """FFT masked Zero-Mean Normalized Cross-Correlation requiring >=94% valid agar overlap."""
    tm = tmask.astype(np.float32)
    n_t = float(tm.sum())
    if n_t < 10:
        return np.full(img.shape, -1.0, dtype=np.float32)

    t_vals = tmpl[tmask]
    t_zero = np.where(tmask, tmpl - float(t_vals.mean()), 0.0).astype(np.float32)
    t_norm = float(np.sqrt(np.sum(t_zero ** 2)))
    if t_norm < 1e-5:
        return np.full(img.shape, -1.0, dtype=np.float32)

    k_t = t_zero[::-1, ::-1]
    k_m = tm[::-1, ::-1]
    img_v = np.where(valid, img, 0.0).astype(np.float32)
    val_f = valid.astype(np.float32)

    valid_cov = fftconvolve(val_f, k_m, mode="same")
    num = fftconvolve(img_v, k_t, mode="same")
    sum_i = fftconvolve(img_v, k_m, mode="same")
    sum_i2 = fftconvolve(img_v * img_v, k_m, mode="same")

    var_i = np.maximum(0.0, sum_i2 - (sum_i * sum_i) / n_t)
    # Regularize variance floor so blank agar noise never yields spurious high ZNCC
    denom = t_norm * np.sqrt(var_i + (n_t * 16.0))
    return np.where(valid_cov >= 0.94 * n_t, num / np.maximum(denom, 1e-6), -1.0).astype(np.float32)


def coregister_oct_to_rgb(
    rgb: np.ndarray,
    mask_3d: np.ndarray,
    agar_z: np.ndarray,
    vol_crop: np.ndarray,
    base_um_per_px: float = FALLBACK_UM_PER_PX,
    is_covered: bool = False,
) -> dict:
    """
    Co-registers an OCT volume's En-Face template onto `rgb` across all rotations (0-360 deg)
    and ±10% local scale refinement. Returns best transform, runner-up score, and confidence.
    """
    fg, edge, valid = build_rgb_agar_features(rgb, is_covered=is_covered)
    ds = 2
    fg_c = resize(fg, (fg.shape[0] // ds, fg.shape[1] // ds), order=1, preserve_range=True, anti_aliasing=True).astype(np.float32)
    ed_c = resize(edge, (edge.shape[0] // ds, edge.shape[1] // ds), order=1, preserve_range=True, anti_aliasing=True).astype(np.float32)
    val_c = sndi.zoom(valid.astype(np.float32), (fg_c.shape[0] / valid.shape[0], fg_c.shape[1] / valid.shape[1]), order=0) > 0.5

    tmpl_c, tedge_c = make_oct_template(mask_3d, agar_z, vol_crop, base_um_per_px * ds)
    base_mask_c = np.ones_like(tmpl_c, dtype=np.float32)

    # Track per-pixel best coarse score & angle across all 36 rotations (10 deg step)
    best_map_c = np.full(fg_c.shape, -1.0, dtype=np.float32)
    best_ang_c = np.zeros(fg_c.shape, dtype=np.int16)
    for ang in range(0, 360, 10):
        rt = rotate(tmpl_c, ang, resize=True, order=1, mode="constant", cval=0.0).astype(np.float32)
        re = rotate(tedge_c, ang, resize=True, order=1, mode="constant", cval=0.0).astype(np.float32)
        rm = rotate(base_mask_c, ang, resize=True, order=0, mode="constant", cval=0.0) > 0.5
        sc = 0.70 * masked_zncc_map(fg_c, val_c, rt, rm) + 0.30 * masked_zncc_map(ed_c, val_c, re, rm)
        better = sc > best_map_c
        best_map_c = np.where(better, sc, best_map_c)
        best_ang_c = np.where(better, ang, best_ang_c)

    # Extract top spatially distinct coarse peaks (separated by >= 22 coarse px = 44 full px)
    peaks = []
    work = best_map_c.copy()
    for _ in range(12):
        cy_c, cx_c = np.unravel_index(np.argmax(work), work.shape)
        val_p = float(work[cy_c, cx_c])
        if val_p <= 0.0:
            break
        peaks.append((val_p, int(best_ang_c[cy_c, cx_c]), int(cx_c * ds), int(cy_c * ds)))
        y0, y1 = max(0, cy_c - 22), min(work.shape[0], cy_c + 23)
        x0, x1 = max(0, cx_c - 22), min(work.shape[1], cx_c + 23)
        work[y0:y1, x0:x1] = -1.0

    if not peaks:
        return {
            "status": "no_valid_match",
            "confidence": "low",
            "scale_um_per_px": base_um_per_px,
            "rotation_deg": 0.0,
            "cx_rgb": 0.0,
            "cy_rgb": 0.0,
            "match_score": 0.0,
            "second_best_score": 0.0,
            "score_margin": 0.0,
            "n_ambiguous_candidates": 0,
        }

    # Full-resolution refinement (angle +-8 deg step 2, scale +-10% step 5%) around top 5 peaks
    refined = []
    for _, ang0, cx0, cy0 in peaks[:5]:
        best_r = (-1.0, float(ang0), base_um_per_px, cx0, cy0)
        pad = 95
        y0, y1 = max(0, cy0 - pad), min(fg.shape[0], cy0 + pad)
        x0, x1 = max(0, cx0 - pad), min(fg.shape[1], cx0 + pad)
        fg_p, ed_p, va_p = fg[y0:y1, x0:x1], edge[y0:y1, x0:x1], valid[y0:y1, x0:x1]
        for s_mult in (0.90, 0.95, 1.00, 1.05, 1.10):
            um_px = round(base_um_per_px * s_mult, 2)
            tf, te = make_oct_template(mask_3d, agar_z, vol_crop, um_px)
            bm = np.ones_like(tf, dtype=np.float32)
            for dang in range(-8, 9, 2):
                ang = float((ang0 + dang) % 360)
                rt = rotate(tf, ang, resize=True, order=1, mode="constant", cval=0.0).astype(np.float32)
                re = rotate(te, ang, resize=True, order=1, mode="constant", cval=0.0).astype(np.float32)
                rm = rotate(bm, ang, resize=True, order=0, mode="constant", cval=0.0) > 0.5
                if rt.shape[0] >= fg_p.shape[0] or rt.shape[1] >= fg_p.shape[1]:
                    continue
                sc_m = 0.70 * masked_zncc_map(fg_p, va_p, rt, rm) + 0.30 * masked_zncc_map(ed_p, va_p, re, rm)
                ly, lx = np.unravel_index(np.argmax(sc_m), sc_m.shape)
                v_sc = float(sc_m[ly, lx])
                if v_sc > best_r[0]:
                    best_r = (v_sc, ang, um_px, x0 + int(lx), y0 + int(ly))
        refined.append(best_r)

    refined.sort(reverse=True)
    best_sc, best_ang, best_um, best_cx, best_cy = refined[0]
    second_sc = refined[1][0] if len(refined) > 1 else 0.0
    margin = best_sc - second_sc
    n_ambig = sum(1 for r in refined if r[0] >= best_sc - 0.03)
    # Count additional coarse peaks close to the coarse top peak to flag multi-identical-colony dishes
    if len(peaks) > 1:
        n_ambig = max(n_ambig, sum(1 for p in peaks if p[0] >= peaks[0][0] - 0.035))

    if best_sc >= 0.50 and margin >= 0.038:
        conf = "high"
    elif best_sc >= 0.55 and margin < 0.038:
        conf = "ambiguous_multi_colony"
    elif best_sc >= 0.38:
        conf = "medium"
    else:
        conf = "low"

    return {
        "status": "ok",
        "confidence": conf,
        "scale_um_per_px": best_um,
        "rotation_deg": best_ang,
        "cx_rgb": float(best_cx),
        "cy_rgb": float(best_cy),
        "match_score": round(best_sc, 4),
        "second_best_score": round(max(0.0, second_sc), 4),
        "score_margin": round(margin, 4),
        "n_ambiguous_candidates": int(n_ambig),
    }


def save_coreg_overlay_png(
    rgb: np.ndarray,
    mask_3d: np.ndarray,
    agar_z: np.ndarray,
    vol_crop: np.ndarray,
    summary: dict,
    c_rx: np.ndarray,
    c_ry: np.ndarray,
    a_rx: np.ndarray,
    a_ry: np.ndarray,
    out_png: str,
):
    """Saves a 3-panel co-registration overlay PNG (full dish, zoomed RGB, RGB + OCT contours/features)."""
    cx = float(summary["oct_center_rgb_x_px"])
    cy = float(summary["oct_center_rgb_y_px"])
    ang = float(summary["rotation_deg"])
    um_px = float(summary["scale_um_per_px"])
    corners = oct_fov_corners_rgb(cx, cy, ang, um_px)

    tf, _ = make_oct_template(mask_3d, agar_z, vol_crop, um_px)
    rt = rotate(tf, ang, resize=True, order=1, mode="constant", cval=0.0)

    z = 95
    cxi, cyi = int(round(cx)), int(round(cy))
    y0, y1 = max(0, cyi - z), min(rgb.shape[0], cyi + z)
    x0, x1 = max(0, cxi - z), min(rgb.shape[1], cxi + z)

    overlay = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    oh, ow = rt.shape
    ry0, rx0 = (cyi - y0) - oh // 2, (cxi - x0) - ow // 2
    sy0, sy1 = max(0, ry0), min(overlay.shape[0], ry0 + oh)
    sx0, sx1 = max(0, rx0), min(overlay.shape[1], rx0 + ow)
    if sy1 > sy0 and sx1 > sx0:
        overlay[sy0:sy1, sx0:sx1] = rt[sy0 - ry0 : sy1 - ry0, sx0 - rx0 : sx1 - rx0]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), dpi=160)
    lbl = f"{summary['species']}/{summary['dish']}/{summary['date']}"

    # Panel 1: Full Petri dish RGB + detected dish edges + OCT FOV box
    axes[0].imshow(rgb)
    for d in detect_petri_dishes(rgb):
        axes[0].add_patch(Ellipse(
            (d["cx"], d["cy"]), 2.0 * d["rx_inner"], 2.0 * d["ry_inner"],
            fill=False, edgecolor="#00e5ff", linewidth=1.2, linestyle="--", alpha=0.85,
        ))
        axes[0].add_patch(Ellipse(
            (d["cx"], d["cy"]), 2.0 * d["rx_outer"], 2.0 * d["ry_outer"],
            fill=False, edgecolor="#ff9900", linewidth=1.0, linestyle=":", alpha=0.75,
        ))
    axes[0].add_patch(Polygon(corners, closed=True, fill=False, edgecolor="#00ff66", linewidth=2.0))
    axes[0].set_xlim(0, rgb.shape[1])
    axes[0].set_ylim(rgb.shape[0], 0)
    axes[0].set_title(f"{lbl}\nconf={summary['confidence']} | score={summary['match_score']:.3f}", fontsize=10)
    axes[0].axis("off")

    # Panel 2: Zoomed RGB + OCT FOV box + 1 mm scale bar
    axes[1].imshow(rgb[y0:y1, x0:x1])
    axes[1].add_patch(Polygon(corners - np.array([x0, y0]), closed=True, fill=False, edgecolor="#00ff66", linewidth=1.8))
    bar_px = 1000.0 / um_px
    bx1 = (x1 - x0) - 12
    by = (y1 - y0) - 12
    axes[1].plot([bx1 - bar_px, bx1], [by, by], color="white", linewidth=3.0)
    axes[1].text(bx1 - 0.5 * bar_px, by - 6, "1 mm", color="white", ha="center", va="bottom", fontsize=8, fontweight="bold")
    axes[1].set_title(f"RGB Zoom @({cx:.0f}, {cy:.0f})\nrot={ang:.0f}° | scale={um_px:.1f} µm/px", fontsize=10)
    axes[1].axis("off")

    # Panel 3: Zoomed RGB + OCT contours, centroids (+), and 3D apexes (^)
    axes[2].imshow(rgb[y0:y1, x0:x1])
    axes[2].add_patch(Polygon(corners - np.array([x0, y0]), closed=True, fill=False, edgecolor="#00ff66", linewidth=1.0, linestyle="--"))
    if overlay.max() > 0.25:
        axes[2].contour(overlay, levels=[0.35, 0.70], colors=["#00ffff", "#ff3366"], linewidths=1.3)
    if len(c_rx) > 0:
        axes[2].scatter(c_rx - x0, c_ry - y0, c="#33aaff", marker="+", s=85, linewidths=1.8, label="Centroid")
        axes[2].scatter(a_rx - x0, a_ry - y0, c="#ffee00", marker="^", s=45, edgecolors="black", linewidths=0.5, label="3D Apex")
        axes[2].legend(loc="upper right", fontsize=8, framealpha=0.8)
    axes[2].set_title(f"OCT Overlay (N={summary['n_colonies']})\nCyan=Footprint | Pink=Peak Zone", fontsize=10)
    axes[2].axis("off")

    fig.tight_layout(pad=1.0)
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


# =====================================================================
# 5. SINGLE-SCAN & FULL-DATASET BATCH EXECUTION
# =====================================================================
def coregister_single_scan(
    dcm_path: str,
    rgb_index: dict[tuple[str, str, str], str],
    base_um_per_px: float,
    save_per_scan_csv: bool = True,
    save_overlay_png: bool = True,
) -> tuple[dict, pd.DataFrame]:
    """Co-registers one OCT DICOM scan against its paired RGB photo without altering 3D/noise outputs."""
    meta = oc.parse_oct_path_meta(dcm_path)
    key = (meta["species_lower"], meta["dish"].lower(), meta["date"].lower())
    rgb_path = rgb_index.get(key)
    rgb_name = os.path.basename(rgb_path) if rgb_path else ""

    per_scan_oct_csv = os.path.join(meta["folder"], f"{meta['stem']}.csv")
    df_oct = pd.read_csv(per_scan_oct_csv) if os.path.exists(per_scan_oct_csv) else pd.DataFrame(columns=oc.CSV_COLUMNS)

    def _empty_summary(status: str) -> dict:
        row = {col: 0.0 for col in SCAN_SUMMARY_COLUMNS}
        row.update({
            "species": meta["species"],
            "dish": meta["dish"],
            "date": meta["date"],
            "dcm_file": meta["dcm_file"],
            "rgb_file": rgb_name,
            "status": status,
            "confidence": "none",
            "n_ambiguous_candidates": 0,
            "n_colonies": int(len(df_oct)),
        })
        return row

    if rgb_path is None:
        return _empty_summary("no_matching_rgb"), pd.DataFrame()

    if df_oct.empty:
        return _empty_summary("empty_or_bare_agar"), pd.DataFrame()

    vol, vol_info = oc.load_oct_volume_with_meta(dcm_path)
    v_clean, z_score = oc.normalize_oct_volume(vol)
    if oc.classify_colony_morphology(vol, z_score=z_score) == "filaments":
        seg = pfil.segment_filament_volume(vol, vol_info=vol_info, v_clean=v_clean, z_score=z_score)
    else:
        seg = pdome.segment_dome_volume(vol, species_lower=meta["species_lower"], vol_info=vol_info, v_clean=v_clean, z_score=z_score)

    if seg["status"] != "ok" or seg["features_df"].empty:
        return _empty_summary("empty_or_bare_agar"), pd.DataFrame()

    if df_oct.empty:
        df_oct = seg["features_df"]

    with Image.open(rgb_path) as im:
        rgb = np.asarray(im)

    is_cov = "covered" in rgb_name.lower()
    cr = coregister_oct_to_rgb(
        rgb, seg["binary_mask"], seg["agar_z"], vol,
        base_um_per_px=base_um_per_px, is_covered=is_cov,
    )

    corners = oct_fov_corners_rgb(cr["cx_rgb"], cr["cy_rgb"], cr["rotation_deg"], cr["scale_um_per_px"])
    summary = {
        "species": meta["species"],
        "dish": meta["dish"],
        "date": meta["date"],
        "dcm_file": meta["dcm_file"],
        "rgb_file": rgb_name,
        "status": cr["status"],
        "confidence": cr["confidence"],
        "scale_um_per_px": cr["scale_um_per_px"],
        "rotation_deg": cr["rotation_deg"],
        "oct_center_rgb_x_px": round(cr["cx_rgb"], 2),
        "oct_center_rgb_y_px": round(cr["cy_rgb"], 2),
        "fov_corner0_x": round(float(corners[0, 0]), 2),
        "fov_corner0_y": round(float(corners[0, 1]), 2),
        "fov_corner1_x": round(float(corners[1, 0]), 2),
        "fov_corner1_y": round(float(corners[1, 1]), 2),
        "fov_corner2_x": round(float(corners[2, 0]), 2),
        "fov_corner2_y": round(float(corners[2, 1]), 2),
        "fov_corner3_x": round(float(corners[3, 0]), 2),
        "fov_corner3_y": round(float(corners[3, 1]), 2),
        "match_score": cr["match_score"],
        "second_best_score": cr["second_best_score"],
        "score_margin": cr["score_margin"],
        "n_ambiguous_candidates": cr["n_ambiguous_candidates"],
        "n_colonies": int(len(df_oct)),
    }

    # Map every OCT colony centroid & apex into exact RGB pixel coordinates
    c_rx, c_ry = oct_um_to_rgb_px(
        df_oct["centroid_X_um"].to_numpy(), df_oct["centroid_Y_um"].to_numpy(),
        cr["cx_rgb"], cr["cy_rgb"], cr["rotation_deg"], cr["scale_um_per_px"],
    )
    a_rx, a_ry = oct_um_to_rgb_px(
        df_oct["apex_X_um"].to_numpy(), df_oct["apex_Y_um"].to_numpy(),
        cr["cx_rgb"], cr["cy_rgb"], cr["rotation_deg"], cr["scale_um_per_px"],
    )

    df_out = df_oct.copy()
    df_out["rgb_file"] = rgb_name
    df_out["coreg_status"] = cr["status"]
    df_out["coreg_confidence"] = cr["confidence"]
    df_out["coreg_score"] = cr["match_score"]
    df_out["scale_um_per_px"] = cr["scale_um_per_px"]
    df_out["rotation_deg"] = cr["rotation_deg"]
    df_out["centroid_rgb_x_px"] = np.round(c_rx, 2)
    df_out["centroid_rgb_y_px"] = np.round(c_ry, 2)
    df_out["apex_rgb_x_px"] = np.round(a_rx, 2)
    df_out["apex_rgb_y_px"] = np.round(a_ry, 2)

    if save_per_scan_csv:
        out_csv = os.path.join(meta["folder"], f"{meta['stem']}_coreg_rgb.csv")
        df_out.to_csv(out_csv, index=False)

    if save_overlay_png and cr["status"] == "ok":
        out_png = os.path.join(meta["folder"], f"{meta['stem']}_coreg_rgb.png")
        save_coreg_overlay_png(rgb, seg["binary_mask"], seg["agar_z"], vol, summary, c_rx, c_ry, a_rx, a_ry, out_png)

    df_master_part = df_out.copy()
    df_master_part.insert(0, "dcm_file", meta["dcm_file"])
    df_master_part.insert(0, "date", meta["date"])
    df_master_part.insert(0, "dish", meta["dish"])
    df_master_part.insert(0, "species", meta["species"])
    return summary, df_master_part


def _batch_worker(args):
    dcm, rgb_index, base_um_per_px = args
    t0 = time.time()
    summary, df_col = coregister_single_scan(dcm, rgb_index, base_um_per_px, save_per_scan_csv=True)
    return summary, df_col, time.time() - t0


def run_batch_coregistration(
    oct_root: str = os.path.join("..", "OCT"),
    rgb_root: str = os.path.join("..", "RGB", "white"),
    workers: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    oct_root = os.path.abspath(oct_root)
    rgb_root = os.path.abspath(rgb_root)
    dcms = sorted(glob.glob(os.path.join(oct_root, "**", "*.dcm"), recursive=True))
    if not dcms:
        raise FileNotFoundError(f"No .dcm files found under {oct_root}")

    rgb_index = build_rgb_index(rgb_root)
    base_um_per_px = calibrate_rgb_um_per_px(list(rgb_index.values()))
    n_workers = max(1, min(workers, os.cpu_count() or 1))
    print(f"Auto-calibrated OptiDerm RGB scale: {base_um_per_px:.2f} um/px (55 mm Petri dish rim)")
    print(f"Found {len(dcms)} OCT volumes and {len(rgb_index)} RGB dishes (workers={n_workers})")
    print("=" * 94)

    t_start = time.time()
    scan_rows = []
    colony_dfs = []
    tasks = [(dcm, rgb_index, base_um_per_px) for dcm in dcms]

    if n_workers > 1:
        with cf.ProcessPoolExecutor(max_workers=n_workers) as ex:
            iter_res = list(ex.map(_batch_worker, tasks))
    else:
        iter_res = [_batch_worker(t) for t in tasks]

    for idx, (summary, df_col, dt) in enumerate(iter_res, start=1):
        scan_rows.append(summary)
        if not df_col.empty:
            colony_dfs.append(df_col)
        print(
            f"[{idx:02d}/{len(dcms):02d}] {summary['date']}/{summary['dcm_file']:<28s} "
            f"status={summary['status']:<18s} conf={summary['confidence']:<22s} "
            f"sc={summary['match_score']:.3f} ang={summary['rotation_deg']:5.1f} "
            f"@({summary['oct_center_rgb_x_px']:6.1f},{summary['oct_center_rgb_y_px']:6.1f}) ({dt:.1f}s)"
        )

    df_scans = pd.DataFrame(scan_rows, columns=SCAN_SUMMARY_COLUMNS)
    scan_csv = os.path.join(oct_root, "oct_rgb_coregistration.csv")
    df_scans.to_csv(scan_csv, index=False)

    master_cols = ["species", "dish", "date", "dcm_file"] + oc.CSV_COLUMNS + COLONY_COREG_EXTRA_COLS
    df_colonies = pd.concat(colony_dfs, ignore_index=True) if colony_dfs else pd.DataFrame(columns=master_cols)
    df_colonies = df_colonies[master_cols]
    col_csv = os.path.join(oct_root, "all_colonies_coregistered_rgb.csv")
    df_colonies.to_csv(col_csv, index=False)

    counts = df_scans["status"].value_counts().to_dict()
    confs = df_scans[df_scans["status"] == "ok"]["confidence"].value_counts().to_dict()
    print("=" * 94)
    print(f"Completed in {time.time() - t_start:.1f}s | Statuses: {counts} | Confidences: {confs}")
    print(f"  Scan summary CSV:   {scan_csv}")
    print(f"  Colony features CSV:{col_csv}")
    return df_scans, df_colonies


# =====================================================================
# 6. SYNTHETIC GEOMETRY & CO-REGISTRATION SELF-CHECK
# =====================================================================
def run_self_check():
    """Verifies exact OCT-to-RGB coordinate mapping (<1 px) and synthetic rotated match recovery."""
    # 1. Exact rotation sign check against skimage.transform.rotate
    um_px = 37.0
    th, tw = int(round(OCT_FOV_X_UM / um_px)), int(round(OCT_FOV_Y_UM / um_px))
    test_img = np.zeros((th, tw), dtype=np.float32)
    px_row, px_col = int(0.25 * th), int(0.70 * tw)
    test_img[px_row - 1 : px_row + 2, px_col - 1 : px_col + 2] = 1.0
    test_img[px_row, px_col] = 2.0
    x_um = (px_row + 0.5) * um_px
    y_um = (px_col + 0.5) * um_px
    for ang in (0, 35, 90, 145, 220, 310):
        rot = rotate(test_img, ang, resize=True, order=1, mode="constant", cval=0.0)
        ry, rx = np.unravel_index(np.argmax(rot), rot.shape)
        pred_x, pred_y = oct_um_to_rgb_px(x_um, y_um, rot.shape[1] / 2.0, rot.shape[0] / 2.0, ang, um_px)
        err = float(np.hypot(pred_x - rx, pred_y - ry))
        assert err <= 1.5, f"Rotation mapping error {err:.2f}px at ang={ang}"

    # 2. Synthetic full-dish recovery test (asymmetric 2-colony pattern rotated by 130 deg)
    H, W = 900, 1200
    rgb = np.full((H, W, 3), 75, dtype=np.uint8)
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    out_dish = ((xx - W // 2) ** 2 + (yy - H // 2) ** 2) > (390 ** 2)
    rgb[out_dish] = 10

    # Synthetic 2-colony OCT mask (256 x 256 x 40)
    ox, oy = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    c1 = ((ox - 90) ** 2 + (oy - 100) ** 2) <= 28 ** 2
    c2 = ((ox - 190) ** 2 + (oy - 165) ** 2) <= 18 ** 2
    mask_3d = np.zeros((256, 256, 40), dtype=np.uint8)
    mask_3d[c1, 12:30] = 1
    mask_3d[c2, 16:30] = 1
    agar_z = np.full((256, 256), 30.0, dtype=np.float32)
    vol_crop = mask_3d.astype(np.uint16) * 20000

    true_cx, true_cy, true_ang = 540, 410, 130.0
    tf, _ = make_oct_template(mask_3d, agar_z, vol_crop, um_px)
    rt = rotate(tf, true_ang, resize=True, order=1, mode="constant", cval=0.0)
    rh, rw = rt.shape
    y0, x0 = true_cy - rh // 2, true_cx - rw // 2
    rgb[y0 : y0 + rh, x0 : x0 + rw] = np.clip(
        rgb[y0 : y0 + rh, x0 : x0 + rw].astype(np.float32) + (rt * 60.0)[:, :, None], 0, 255
    ).astype(np.uint8)

    res = coregister_oct_to_rgb(rgb, mask_3d, agar_z, vol_crop, base_um_per_px=um_px, is_covered=True)
    pos_err = float(np.hypot(res["cx_rgb"] - true_cx, res["cy_rgb"] - true_cy))
    ang_err = abs(((res["rotation_deg"] - true_ang + 180.0) % 360.0) - 180.0)
    assert res["status"] == "ok" and res["match_score"] > 0.85, f"Low score: {res}"
    assert pos_err <= 4.0 and ang_err <= 4.0, f"Recovery error pos={pos_err:.1f}px ang={ang_err:.1f}deg"
    print(f"[SELF-CHECK PASSED] Transform mapping verified (<1.5px) & synthetic recovery pos_err={pos_err:.1f}px, ang_err={ang_err:.1f}deg, score={res['match_score']:.3f}.")


def _png_worker(args):
    row, oct_root, rgb_root = args
    folder = os.path.join(oct_root, str(row["species"]), str(row["dish"]), str(row["date"]))
    dcm_path = os.path.join(folder, str(row["dcm_file"]))
    stem = os.path.splitext(str(row["dcm_file"]))[0]
    rgb_path = os.path.join(rgb_root, str(row["species"]), str(row["dish"]), str(row["date"]), str(row["rgb_file"]))
    coreg_csv = os.path.join(folder, f"{stem}_coreg_rgb.csv")
    out_png = os.path.join(folder, f"{stem}_coreg_rgb.png")

    vol, vol_info = oc.load_oct_volume_with_meta(dcm_path)
    v_clean, z_score = oc.normalize_oct_volume(vol)
    sp_l = str(row["species"]).lower()
    if oc.classify_colony_morphology(vol, z_score=z_score) == "filaments":
        seg = pfil.segment_filament_volume(vol, vol_info=vol_info, v_clean=v_clean, z_score=z_score)
    else:
        seg = pdome.segment_dome_volume(vol, species_lower=sp_l, vol_info=vol_info, v_clean=v_clean, z_score=z_score)
    with Image.open(rgb_path) as im:
        rgb = np.asarray(im)
    df_c = pd.read_csv(coreg_csv)
    save_coreg_overlay_png(
        rgb, seg["binary_mask"], seg["agar_z"], vol, row,
        df_c["centroid_rgb_x_px"].to_numpy(), df_c["centroid_rgb_y_px"].to_numpy(),
        df_c["apex_rgb_x_px"].to_numpy(), df_c["apex_rgb_y_px"].to_numpy(),
        out_png,
    )
    return out_png


def render_pngs_from_existing_csv(
    oct_root: str = os.path.join("..", "OCT"),
    rgb_root: str = os.path.join("..", "RGB", "white"),
    workers: int = 4,
) -> list[str]:
    """Renders <dcm_stem>_coreg_rgb.png overlays for all 'ok' rows in oct_rgb_coregistration.csv."""
    oct_root = os.path.abspath(oct_root)
    rgb_root = os.path.abspath(rgb_root)
    scan_csv = os.path.join(oct_root, "oct_rgb_coregistration.csv")
    df_s = pd.read_csv(scan_csv)
    ok_rows = df_s[df_s["status"] == "ok"].to_dict(orient="records")
    n_workers = max(1, min(workers, os.cpu_count() or 1))
    t0 = time.time()
    print(f"Rendering {len(ok_rows)} co-registered overlay PNGs (workers={n_workers})...")
    tasks = [(r, oct_root, rgb_root) for r in ok_rows]
    if n_workers > 1:
        with cf.ProcessPoolExecutor(max_workers=n_workers) as ex:
            pngs = list(ex.map(_png_worker, tasks))
    else:
        pngs = [_png_worker(t) for t in tasks]
    print(f"Rendered {len(pngs)} co-registered PNG overlays in {time.time() - t0:.1f}s.")
    return pngs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OCT-to-RGB Co-Registration Pipeline")
    parser.add_argument("target", nargs="?", default=None, help="Optional single .dcm path")
    parser.add_argument("--oct-root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "OCT"))
    parser.add_argument("--rgb-root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "RGB", "white"))
    parser.add_argument("--png-only", action="store_true", help="Render PNG overlays from existing oct_rgb_coregistration.csv")
    parser.add_argument("--self-check", action="store_true", help="Run synthetic unit check and exit")
    args = parser.parse_args()

    if args.self_check:
        run_self_check()
    elif args.png_only:
        render_pngs_from_existing_csv(args.oct_root, args.rgb_root)
    elif args.target:
        rgb_idx = build_rgb_index(os.path.abspath(args.rgb_root))
        um_px = calibrate_rgb_um_per_px(list(rgb_idx.values()))
        s, dfc = coregister_single_scan(args.target, rgb_idx, um_px, save_per_scan_csv=True, save_overlay_png=True)
        print(f"[COREG] {s['date']}/{s['dcm_file']} | status={s['status']} ({s['confidence']}) | sc={s['match_score']:.3f} | ang={s['rotation_deg']:.1f}deg | @({s['oct_center_rgb_x_px']},{s['oct_center_rgb_y_px']}) | N={s['n_colonies']}")
    else:
        run_batch_coregistration(args.oct_root, args.rgb_root)
