"""
Pipeline 2: High-Resolution 3D Filamentous & Hyphal Molds.
Handles: Afla, Afum, Trub (aerial conidiophore forests, sparse branching stalks,
woolly mycelial mats, flush/subsurface radial hyphae, and empty bare-agar mold plates).

Runnable standalone:
    python pipeline_filaments.py <path_to_dcm_or_bscan_folder>
"""

import os
import sys
import time
import numpy as np
import scipy.ndimage as sndi
from skimage.measure import label, regionprops

import oct_core as oc


def _hysteresis_3d(
    core: np.ndarray,
    supp: np.ndarray,
    anchor_zone: np.ndarray | None = None,
    min_vox: int = 60,
    unanchored_min_vox: int = 500,
) -> tuple[np.ndarray, int]:
    """
    Keeps 3D connected components of `supp` that touch `core`, have >= `min_vox` voxels,
    and either grow out of `anchor_zone` (near the agar surface) or exceed `unanchored_min_vox`.
    Eliminates floating airborne speckle noise without clipping genuine tall aerial stalks.
    Returns (mask_3d, max_component_voxels).
    """
    if not np.any(core):
        return np.zeros_like(supp, dtype=bool), 0
    l3, n3 = sndi.label(supp)
    if n3 == 0:
        return np.zeros_like(supp, dtype=bool), 0
    hit = np.unique(l3[core])
    hit = hit[hit > 0]
    if len(hit) == 0:
        return np.zeros_like(supp, dtype=bool), 0

    counts = np.bincount(l3.ravel())
    keep = np.zeros(n3 + 1, dtype=bool)
    if anchor_zone is not None:
        anchored = np.zeros(n3 + 1, dtype=bool)
        anc_ids = np.unique(l3[anchor_zone & supp])
        anchored[anc_ids[anc_ids > 0]] = True
        keep[hit] = (counts[hit] >= min_vox) & (anchored[hit] | (counts[hit] >= unanchored_min_vox))
    else:
        keep[hit] = counts[hit] >= min_vox

    kept_counts = counts[keep]
    max_comp = int(kept_counts.max()) if len(kept_counts) > 0 else 0
    return keep[l3], max_comp


def segment_filament_volume(
    vol_crop: np.ndarray,
    xy_step: int = oc.DEFAULT_XY_STEP,
    z_step: int = oc.DEFAULT_Z_STEP,
    vol_info: dict | None = None,
    v_clean: np.ndarray | None = None,
    z_score: np.ndarray | None = None,
) -> dict:
    """
    Runs 2x-resolution denoising, mold-lawn vs. sparse-agar baseline fitting,
    3D hysteresis filament extraction, and continuous sub-voxel isosurface meshing.
    """
    nx, ny, nz = vol_crop.shape
    spacing_um = vol_info["spacing_um"] if vol_info else oc.SPACING_UM
    z_top = vol_info["z_top"] if vol_info else oc.Z_CROP_TOP
    full_z = vol_info["native_shape"][2] if vol_info else oc.NATIVE_SHAPE[2]
    eff_spacing = oc.effective_spacing_um(xy_step, z_step, spacing_um=spacing_um)
    empty_df = oc.extract_colony_features(
        None, np.zeros((nx, ny), dtype=np.float32),
        xy_step=xy_step, z_step=z_step, z_top=z_top, full_z_voxels=full_z, spacing_um=spacing_um,
    )

    if v_clean is None or z_score is None:
        v_clean, z_score = oc.normalize_oct_volume(vol_crop)
    surf = oc.extract_primary_surface(z_score, gap_size=10, peak_anchored=False)
    hs = surf["hs"]

    if not np.any(hs):
        return {
            "status": "empty_or_bare_agar",
            "regime": "NO_SIGNAL",
            "pipeline": "filaments",
            "binary_mask": np.zeros((nx, ny, nz), dtype=np.uint8),
            "agar_z": np.full((nx, ny), nz * 0.5, dtype=np.float32),
            "mesh": None,
            "features_df": empty_df,
            "v_clean": v_clean,
        }

    is_mold_lawn = (surf["sub_ratio"] >= 1.0) and (surf["th_p15"] >= 15.0) and (surf["r_top"] >= 4.0)
    is_flush_candidate = (
        (not is_mold_lawn)
        and (surf["r_top"] <= 2.0)
        and (surf["h98_top_q"] <= 6.8)
        and (surf["hmax_top_q"] <= 28.0)
    )
    agar_z, agar_mad = oc.fit_agar_surface(surf, nz, use_bottom=is_mold_lawn, thin_bare=True)

    # High-detail 3D scalar field preserves individual 15-30 um conidiophore stalks & air gaps
    z_fine = sndi.gaussian_filter(np.clip(z_score, -2.0, 8.0), sigma=(0.75, 0.75, 0.75))
    z_fine[:, :, :4] = 0.0
    # Suppress residual 1-frame B-scan horizontal saturation sheets that lack X-neighbor support
    zf_xmed = sndi.median_filter(z_fine, size=(3, 1, 1))
    z_fine = np.minimum(z_fine, zf_xmed + 0.85)

    zg = np.arange(nz, dtype=np.float32)[None, None, :]

    # Above-agar axial spectrometer streak filter removes even multi-frame horizontal streak tubes (#06, #08, #09)
    row_z25 = oc._fast_axis_quantile(z_fine, 0.25, axis=1)
    row_streak = np.maximum(0.0, row_z25 - sndi.minimum_filter1d(row_z25, size=13, axis=1) - 0.18)
    above_floor = zg <= (agar_z[:, :, None] - 9.0)
    z_fine = np.where(above_floor, z_fine - row_streak[:, None, :], z_fine)

    if not is_flush_candidate:
        if is_mold_lawn:
            regime = "MOLD_LAWN"
            band = (zg <= (agar_z[:, :, None] - 1.0)) & (zg >= (agar_z[:, :, None] - 165.0))
            anchor = (zg <= (agar_z[:, :, None] - 1.0)) & (zg >= (agar_z[:, :, None] - 38.0))
            mask_3d, max_comp = _hysteresis_3d(
                (z_fine > 2.25) & band, (z_fine > 1.60) & band,
                anchor_zone=anchor, min_vox=60, unanchored_min_vox=2800,
            )
            iso_level = 1.85
        else:
            # Suppress narrow vertical saturation plumes shooting into air above bright spores (#11 Afum_5)
            col_sat = sndi.binary_dilation(np.max(vol_crop, axis=2) >= 55000, iterations=1)
            plume_air = col_sat[:, :, None] & (zg < (surf["tz_fill"][:, :, None] - 4.0)) & (surf["z_env"] < 2.3)
            z_fine = np.where(plume_air, np.minimum(z_fine, 1.2), z_fine)

            near_agar = (zg >= agar_z[:, :, None] - 4.0) & (zg <= agar_z[:, :, None] + 8.0)
            near_max = np.max(np.where(near_agar, vol_crop, 0), axis=2)
            is_mirror = near_max >= 48000
            base_m = 3.2 if surf["r_top"] <= 2.5 else 4.0
            margin = np.where(is_mirror, max(7.5, 4.2 * agar_mad), max(base_m, 2.5 * agar_mad))
            band = (zg <= (agar_z[:, :, None] - margin[:, :, None])) & (zg >= (agar_z[:, :, None] - 165.0))
            anchor = (zg <= (agar_z[:, :, None] - margin[:, :, None])) & (zg >= (agar_z[:, :, None] - margin[:, :, None] - 10.0))
            mask_3d, max_comp = _hysteresis_3d(
                (z_fine > 2.35) & band, (z_fine > 1.72) & band,
                anchor_zone=anchor, min_vox=80, unanchored_min_vox=2800,
            )
            iso_level = 1.90
            regime = "AERIAL_MOLD"

        aerial_vox = int(mask_3d.sum())
        min_aerial_vox = max(900, int(0.035 * nx * ny))
        if aerial_vox >= min_aerial_vox and max_comp >= 300:
            has_col = np.any(mask_3d, axis=2)
            top_m = np.where(has_col, np.argmax(mask_3d, axis=2), nz).astype(np.float32)
            max_aerial_h = float(np.max(np.where(has_col, agar_z - top_m, 0.0)))
        else:
            max_aerial_h = 0.0

        if aerial_vox >= min_aerial_vox and max_comp >= 300 and max_aerial_h >= 8.0:
            # Dilate support by 1 voxel so continuous z_fine tapers cleanly across iso_level
            field_support = sndi.binary_dilation(mask_3d, iterations=1) & band
            scalar_field = np.where(field_support, z_fine, 0.0).astype(np.float32)
            mesh = oc.build_isosurface_mesh(scalar_field, agar_z, eff_spacing, level=iso_level, smooth_iters=3)
            binary_mask = mask_3d.astype(np.uint8)
            features_df = oc.extract_colony_features(
                binary_mask, agar_z,
                xy_step=xy_step, z_step=z_step, z_top=z_top, full_z_voxels=full_z,
                spacing_um=spacing_um, min_area_sub=20,
            )
            if mesh is not None and not features_df.empty:
                return {
                    "status": "ok",
                    "regime": regime,
                    "pipeline": "filaments",
                    "binary_mask": binary_mask,
                    "agar_z": agar_z,
                    "mesh": mesh,
                    "features_df": features_df,
                    "v_clean": v_clean,
                }

    # Mode B: Flush / subsurface branching radial hyphae (e.g. germinating #03) vs. empty agar (#10)
    # Germinating flush molds penetrate into the top ~15-35 um of agar and break the specular mirror as
    # a star-shaped dark radial network, rather than rising high into air.
    tz_bg = sndi.percentile_filter(surf["tz_fill"].astype(np.float32), 80, size=31)
    h_global = np.where(hs, np.maximum(0.0, agar_z - np.nan_to_num(surf["top_z"], nan=nz)), 0.0)
    h_local = np.where(hs, np.maximum(0.0, tz_bg - np.nan_to_num(surf["top_z"], nan=nz)), 0.0)
    h_map = np.minimum(h_global, h_local)

    near_agar = (zg >= agar_z[:, :, None] - 4.0) & (zg <= agar_z[:, :, None] + 10.0)
    near_max = np.max(np.where(near_agar, vol_crop, 0), axis=2)
    pz_sig = np.argmax(np.where(surf["sig_p"], v_clean, -1.0), axis=2).astype(np.float32)
    med_mirror = sndi.median_filter(near_max.astype(np.float32), size=27)
    bg_mirror = sndi.percentile_filter(near_max.astype(np.float32), 90, size=31)
    is_smooth_mirror = (near_max >= 42000) & (near_max >= 0.70 * bg_mirror) & ((agar_z - pz_sig) <= 5.5) & (h_map <= 22.0)
    h_clean = np.where(is_smooth_mirror, 0.0, h_map).astype(np.float32)

    # Star-shaped dark radial hyphae breaking a genuine specular mirror (requires >=20% specular plate, e.g. #03)
    sat_frac_mold = float(np.mean(np.max(vol_crop, axis=2) >= 54000))
    spider_mirror = np.zeros((nx, ny), dtype=bool)
    if sat_frac_mold >= 0.20:
        p75_mirror = sndi.percentile_filter(near_max.astype(np.float32), 75, size=19)
        mirror_break = (p75_mirror >= 38000) & (near_max < 0.68 * p75_mirror)
        mirror_break = sndi.binary_closing(mirror_break, structure=np.ones((3, 3), dtype=bool))
        lm = label(mirror_break)
        for p in regionprops(lm):
            r0, c0, r1, c1 = p.bbox
            touches_3_borders = int(r0 <= 1) + int(c0 <= 1) + int(r1 >= nx - 1) + int(c1 >= ny - 1) >= 2
            if p.area >= 150 and p.solidity < 0.72 and not touches_3_borders:
                spider_mirror |= (lm == p.label)

    # Raised central spore/hypha hubs (rejects empty noisy agar like #10 where max h95 < 5)
    raised_2d = (h_clean >= max(3.5, 2.2 * agar_mad)) & (near_max >= 26000) & (surf["thick"] >= surf["th_p15"] + 4.0)
    lr = label(raised_2d)
    raised_hub = np.zeros((nx, ny), dtype=bool)
    for p in regionprops(lr):
        if p.area >= 45 and float(np.percentile(h_clean[lr == p.label], 95)) >= 6.5:
            raised_hub |= (lr == p.label)

    cand_flush = sndi.binary_closing(spider_mirror | raised_hub, structure=np.ones((5, 5), dtype=bool))
    if not np.any(cand_flush):
        return {
            "status": "empty_or_bare_agar",
            "regime": "BARE_AGAR",
            "pipeline": "filaments",
            "binary_mask": np.zeros((nx, ny, nz), dtype=np.uint8),
            "agar_z": agar_z,
            "mesh": None,
            "features_df": empty_df,
            "v_clean": v_clean,
        }

    col_2d = cand_flush
    sub_band = (zg >= agar_z[:, :, None] + 4.0) & (zg <= agar_z[:, :, None] + 18.0)

    # Reconstruct 3D radial hyphae thickness from subsurface penetration + surface prominence
    sub_depth = np.max(np.where(sub_band & (z_fine > 2.3), zg - agar_z[:, :, None], 0.0), axis=2)
    h_flush = np.where(col_2d, np.clip(np.maximum(h_map + 0.5 * sub_depth, 4.5), 4.5, 22.0), 0.0)
    num = sndi.gaussian_filter(h_flush, sigma=0.8)
    den = sndi.gaussian_filter(col_2d.astype(np.float32), sigma=0.8)
    h_smooth = np.where(col_2d, num / np.maximum(den, 1e-6), 0.0)
    top_map = (agar_z - np.maximum(h_smooth, 1.5)).astype(np.float32)
    bot_map = agar_z.copy()

    binary_mask = (
        col_2d[:, :, None]
        & (zg >= top_map[:, :, None])
        & (zg <= bot_map[:, :, None])
    ).astype(np.uint8)
    mesh = oc.build_heightfield_solid_mesh(col_2d, top_map, bot_map, agar_z, nz, eff_spacing, smooth_iters=3)
    features_df = oc.extract_colony_features(
        binary_mask, agar_z,
        xy_step=xy_step, z_step=z_step, z_top=z_top, full_z_voxels=full_z,
        spacing_um=spacing_um, min_area_sub=25,
    )

    if mesh is None or features_df.empty:
        return {
            "status": "empty_or_bare_agar",
            "regime": "BARE_AGAR",
            "pipeline": "filaments",
            "binary_mask": np.zeros((nx, ny, nz), dtype=np.uint8),
            "agar_z": agar_z,
            "mesh": None,
            "features_df": empty_df,
            "v_clean": v_clean,
        }

    return {
        "status": "ok",
        "regime": "FLUSH_HYPHAE",
        "pipeline": "filaments",
        "binary_mask": binary_mask,
        "agar_z": agar_z,
        "mesh": mesh,
        "features_df": features_df,
        "v_clean": v_clean,
    }


def process_filament_file(
    dcm_path: str,
    save_html: bool = True,
    save_csv: bool = True,
    remove_stale_html_if_empty: bool = True,
) -> dict:
    """Runs Pipeline 2 end-to-end on one filamentous mold OCT DICOM and writes .csv + .html."""
    t0 = time.time()
    meta = oc.parse_oct_path_meta(dcm_path)
    vol, vol_info = oc.load_oct_volume_with_meta(dcm_path)
    res = segment_filament_volume(vol, vol_info=vol_info)
    res["meta"] = meta
    res["vol_info"] = vol_info

    csv_path = os.path.join(meta["folder"], f"{meta['stem']}.csv")
    html_path = os.path.join(meta["folder"], f"{meta['stem']}.html")

    if save_csv:
        res["features_df"].to_csv(csv_path, index=False)
        res["csv_path"] = csv_path

    if save_html:
        if res["status"] == "ok" and res["mesh"] is not None:
            title = f"{meta['species']} ({res['regime']}) Elevation (um)"
            oc.save_interactive_html(res["mesh"], html_path, title=title)
            res["html_path"] = html_path
        elif remove_stale_html_if_empty and os.path.exists(html_path):
            os.remove(html_path)
            res["html_path"] = None
        else:
            res["html_path"] = None

    res["elapsed_s"] = time.time() - t0
    return res


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python pipeline_filaments.py <path_to_dcm_or_bscan_folder>")
        sys.exit(1)
    out = process_filament_file(sys.argv[1])
    n_col = len(out["features_df"])
    pts = out["mesh"].n_points if out["mesh"] is not None else 0
    print(f"[FILAMENTS] {out['meta']['rel_label']} | status={out['status']} ({out['regime']}) | colonies={n_col} | mesh_pts={pts:,} | {out['elapsed_s']:.1f}s")
