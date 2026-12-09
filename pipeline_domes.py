"""
Pipeline 1: Bacterial & Yeast Domes, Micro-Colonies, Streaks, and Undulating Biofilms.
Handles: Calb, Ckru, Cpar, Ctro, Eclo, Ecol, Efae, Kaer, Kpne, Mgui, Paer, Saur, Sepi, Spyo
(and flags AO / empty bare-agar plates cleanly as 0 colonies).

Runnable standalone:
    python pipeline_domes.py <path_to_dcm_or_bscan_folder>
"""

import os
import sys
import time
import numpy as np
import scipy.ndimage as sndi
from skimage.measure import label, regionprops

import oct_core as oc


def segment_dome_volume(
    vol_crop: np.ndarray,
    species_lower: str = "",
    xy_step: int = oc.DEFAULT_XY_STEP,
    z_step: int = oc.DEFAULT_Z_STEP,
    vol_info: dict | None = None,
    v_clean: np.ndarray | None = None,
    z_score: np.ndarray | None = None,
) -> dict:
    """
    Runs 2x-resolution denoising, 3-regime agar baseline fitting, bare-agar rejection,
    specular mirror suppression, hysteresis segmentation, crown despiking, and sub-voxel
    watertight 3D mesh reconstruction for non-filamentous colonies.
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
    surf = oc.extract_primary_surface(z_score)
    hs = surf["hs"]
    top_z = surf["top_z"]
    thick = surf["thick"]
    th_p10 = surf["th_p10"]
    th_p15 = surf["th_p15"]
    sub_ratio = surf["sub_ratio"]
    h98_top_q = surf["h98_top_q"]
    hmax_top_q = surf["hmax_top_q"]

    if not np.any(hs):
        return {
            "status": "empty_or_bare_agar",
            "regime": "NO_SIGNAL",
            "pipeline": "domes",
            "binary_mask": np.zeros((nx, ny, nz), dtype=np.uint8),
            "agar_z": np.full((nx, ny), nz * 0.5, dtype=np.float32),
            "mesh": None,
            "features_df": empty_df,
            "v_clean": v_clean,
        }

    sat_frac = float(np.mean(np.max(vol_crop, axis=2) >= 54000))
    is_full_colony = (
        (th_p10 >= 28.0)
        and (h98_top_q < 22.0)
        and (hmax_top_q < 30.0)
        and ((sub_ratio >= 0.62) or (sub_ratio >= 0.54 and sat_frac < 0.25) or (sat_frac >= 0.65))
    )

    zg = np.arange(nz, dtype=np.float32)[None, None, :]

    if is_full_colony:
        regime = "FULL_COLONY"
        agar_z, _ = oc.fit_agar_surface(surf, nz, use_bottom=True, thin_bare=False)
        col_2d = hs & (thick >= 16.0)
        if not np.any(col_2d):
            col_2d = hs.copy()

        tz_in = np.where(col_2d, np.nan_to_num(top_z, nan=agar_z), agar_z).astype(np.float32)
        tz_med = sndi.median_filter(tz_in, size=7, mode="nearest")
        tz_despike = np.where((tz_med - tz_in) >= 5.5, tz_med, tz_in)

        # Inpaint localized saturated specular chimneys & narrow spikes on FULL_COLONY
        col_sat = sndi.binary_dilation(np.max(vol_crop, axis=2) >= 56000, iterations=3) & col_2d
        sat_ratio_col = float(np.sum(col_sat)) / max(1.0, float(np.sum(col_2d)))
        if 0.0 < sat_ratio_col < 0.25:
            valid_ns = col_2d & (~col_sat)
            if np.any(valid_ns):
                w_ns = sndi.gaussian_filter(valid_ns.astype(np.float32), sigma=7.0)
                tz_inp = sndi.gaussian_filter(np.where(valid_ns, tz_despike, 0.0), sigma=7.0) / np.maximum(w_ns, 1e-6)
                tz_despike = np.where(col_sat & ((tz_inp - tz_despike) >= 2.0), tz_inp, tz_despike)
        tz_med19 = sndi.median_filter(tz_despike, size=19, mode="nearest")
        tz_despike = np.where((tz_med19 - tz_despike) >= 7.5, tz_med19, tz_despike)

        # Anchor giant broad convex domes (e.g. Saur_1/5, Kaer_2/3) to their tapered outer rim
        # so subsurface agar scatter never forms a vertical rectangular brick pedestal.
        xx, yy = np.meshgrid(np.linspace(-1.0, 1.0, nx), np.linspace(-1.0, 1.0, ny), indexing="ij")
        r2 = xx ** 2 + yy ** 2
        h_det = agar_z - tz_despike
        c_mask = col_2d & (r2 <= 0.30)
        o_mask = col_2d & (r2 >= 0.90)
        if np.sum(c_mask) >= 100 and np.sum(o_mask) >= 100:
            arch = float(np.median(h_det[c_mask]) - np.percentile(h_det[o_mask], 25))
            if arch >= 11.0:
                rim_excess = float(np.percentile(h_det[col_2d], 5)) - 3.5
                if rim_excess > 2.0:
                    agar_z = (agar_z - rim_excess).astype(np.float32)
                    col_2d = col_2d & ((agar_z - tz_despike) >= 1.5)

        pad = np.pad(col_2d, 4, mode="edge")
        pad = sndi.binary_opening(pad, structure=np.ones((3, 3), dtype=bool))
        pad = sndi.binary_closing(pad, structure=np.ones((5, 5), dtype=bool))
        col_2d = sndi.binary_fill_holes(pad[4:-4, 4:-4])

        # Crisp sigma=0.9 preserves undulating biofilm waves and gentle dome arches
        num = sndi.gaussian_filter(np.where(col_2d, tz_despike, 0.0), sigma=0.9)
        den = sndi.gaussian_filter(col_2d.astype(np.float32), sigma=0.9)
        top_map = np.where(col_2d, num / np.maximum(den, 1e-6), agar_z)
        top_map = np.minimum(top_map, agar_z - 1.5).astype(np.float32)
        bot_map = agar_z.copy()
        smooth_iters = 4
    else:
        regime = "THIN_AGAR" if th_p10 <= 21.0 else "TURBID_SLAB"
        agar_z, agar_mad = oc.fit_agar_surface(surf, nz, use_bottom=False, thin_bare=(regime == "THIN_AGAR"))
        h_map = np.where(hs, np.maximum(0.0, agar_z - np.nan_to_num(top_z, nan=nz)), 0.0)

        # Suppress specular bare-agar mirror bloom on THIN_AGAR without touching full shiny plates
        if regime == "THIN_AGAR" and sat_frac < 0.65:
            near_agar = (zg >= agar_z[:, :, None] - 4.0) & (zg <= agar_z[:, :, None] + 10.0)
            near_max = np.max(np.where(near_agar, vol_crop, 0), axis=2)
            pz_sig = np.argmax(np.where(surf["sig_p"], v_clean, -1.0), axis=2).astype(np.float32)
            is_sat_bloom = (near_max >= 50000) & ((agar_z - pz_sig) <= 5.5) & (h_map <= 32.0)
        else:
            near_max = None
            is_sat_bloom = np.zeros((nx, ny), dtype=bool)

        h_clean = np.where(is_sat_bloom, 0.0, h_map).astype(np.float32)
        h_s = sndi.median_filter(h_clean, size=3)
        h_p98 = float(np.percentile(h_s, 98))
        h_p995 = float(np.percentile(h_s, 99.5))
        h_ref = max(h_p98, h_p995)

        if regime == "TURBID_SLAB":
            seed_th = max(4.2, min(10.0, 0.28 * h_ref))
            skirt_th = max(2.6, 1.8 * agar_mad)
        else:
            seed_th = max(5.2, min(12.0, 0.30 * h_ref))
            skirt_th = max(3.0, 2.2 * agar_mad)

        seed_2d = h_s >= seed_th
        if regime == "THIN_AGAR" and th_p15 <= 13.0 and h_p98 >= 22.0:
            skirt_2d = (h_clean >= skirt_th) | (
                hs & (~is_sat_bloom) & (thick >= max(th_p15 + 12.0, 24.0)) & (h_clean >= 1.5)
            )
        else:
            skirt_2d = h_clean >= skirt_th

        if np.any(seed_2d):
            l_sk, _ = sndi.label(skirt_2d)
            hit = np.unique(l_sk[seed_2d])
            col_2d = np.isin(l_sk, hit[hit > 0])
        else:
            col_2d = np.zeros((nx, ny), dtype=bool)

        # Fill enclosed interior holes first so translucent-center domes (#58) keep true solidity
        col_2d = sndi.binary_fill_holes(col_2d)

        # Validate & prune components (rejects empty bare-agar glare & right-side agar specks)
        z_peak_2d = np.max(np.where(surf["sig_p"], surf["z_env"], 0.0), axis=2)
        l2 = label(col_2d)
        valid_props = []
        for p in regionprops(l2):
            if p.area < 55:
                continue
            comp = l2 == p.label
            comp_h = h_clean[comp]
            h95 = float(np.percentile(comp_h, 95))
            # Cubic-height weighting + thickness ensures compact domes (#72) beat wide shallow border glare
            med_th = float(np.median(thick[comp]))
            vol_score = float(np.sum(comp_h ** 3)) * max(1.0, med_th - th_p15)
            mean_z = float(np.mean(z_peak_2d[comp]))
            if h95 >= 6.8 and mean_z >= 2.10:
                valid_props.append((p, h95, vol_score))

        if not valid_props:
            return {
                "status": "empty_or_bare_agar",
                "regime": regime,
                "pipeline": "domes",
                "binary_mask": np.zeros((nx, ny, nz), dtype=np.uint8),
                "agar_z": agar_z,
                "mesh": None,
                "features_df": empty_df,
                "v_clean": v_clean,
            }

        # Pick dominant colony by height^3 * thickness score so true domes beat wide shallow edge glare
        dom_p, dom_h95, _ = max(valid_props, key=lambda x: x[2])
        max_a = max(p.area for p, _, _ in valid_props)
        max_h95 = max(h95 for _, h95, _ in valid_props)
        is_smooth_dome = (dom_p.solidity >= 0.84) and (dom_h95 >= 14.0) and (dom_p.area >= 400)

        keep_lbls = []
        for p, h95, _ in valid_props:
            if is_smooth_dome:
                if (p.area >= max(160, 0.18 * dom_p.area)) and (h95 >= max(9.5, 0.66 * dom_h95)) and (p.solidity >= 0.75):
                    keep_lbls.append(p.label)
            else:
                if (p.area >= max(55, 0.03 * max_a)) and (h95 >= max(6.8, 0.35 * max_h95)):
                    keep_lbls.append(p.label)
        if not keep_lbls:
            keep_lbls = [dom_p.label]
        col_2d = np.isin(l2, keep_lbls)

        # Recover tiny circular micro-colonies sitting inside saturated mirror bands (e.g. #16)
        micro_cap_z = None
        if regime == "THIN_AGAR" and near_max is not None and sat_frac >= 0.25 and max_a < 900:
            bg_mir = sndi.percentile_filter(near_max.astype(np.float32), 90, size=31)
            holes = sndi.binary_fill_holes((bg_mir >= 35000) & (near_max < 0.65 * bg_mir))
            lh = label(holes)
            micro_cap_z = np.full((nx, ny), np.nan, dtype=np.float32)
            for hp in regionprops(lh):
                r0, c0, r1, c1 = hp.bbox
                if r0 < 8 or c0 < 8 or r1 > nx - 8 or c1 > ny - 8:
                    continue
                if 80 <= hp.area <= 450 and hp.solidity >= 0.90 and hp.eccentricity <= 0.76:
                    hm = lh == hp.label
                    if not np.any(hm & col_2d):
                        col_2d = col_2d | hm
                        dist = sndi.distance_transform_edt(hm)
                        rad = max(float(dist.max()), 1.0)
                        cap_h = 8.0 * np.maximum(0.0, 1.0 - ((1.0 - dist / rad) ** 2))
                        micro_cap_z = np.where(hm, agar_z - cap_h, micro_cap_z)

        # Edge-padded morphology prevents border erosion cliff cutoffs on FOV-touching domes
        pad_w = 6
        open_sz = 5 if (is_smooth_dome and dom_p.area >= 1500) else 3
        close_sz = 7 if is_smooth_dome else 5
        pad = np.pad(col_2d, pad_w, mode="edge")
        pad = sndi.binary_opening(pad, structure=np.ones((open_sz, open_sz), dtype=bool))
        pad = sndi.binary_closing(pad, structure=np.ones((close_sz, close_sz), dtype=bool))
        col_2d = pad[pad_w:-pad_w, pad_w:-pad_w]
        if is_smooth_dome or max_a < 1500:
            col_2d = sndi.binary_fill_holes(col_2d)

        tz_base = top_z
        if micro_cap_z is not None:
            tz_base = np.where(np.isfinite(micro_cap_z), np.minimum(np.nan_to_num(top_z, nan=agar_z), micro_cap_z), top_z)
        tz_in = np.where(col_2d, np.nan_to_num(tz_base, nan=agar_z), agar_z).astype(np.float32)
        despike_sz = 5 if dom_p.area < 600 else 7
        tz_med = sndi.median_filter(tz_in, size=despike_sz, mode="nearest")
        tz_despike = np.where((tz_med - tz_in) >= 5.0, tz_med, tz_in)

        # Stage-2 despike: smoothly inpaint localized saturated A-scan chimneys & shoulder glints
        if dom_p.area >= 1200:
            col_sat = sndi.binary_dilation(np.max(vol_crop, axis=2) >= 55000, iterations=3) & col_2d
            sat_ratio_col = float(np.sum(col_sat)) / max(1.0, float(np.sum(col_2d)))
            if 0.0 < sat_ratio_col < 0.25:
                valid_ns = col_2d & (~col_sat)
                if np.any(valid_ns):
                    w_ns = sndi.gaussian_filter(valid_ns.astype(np.float32), sigma=7.0)
                    tz_inp = sndi.gaussian_filter(np.where(valid_ns, tz_despike, 0.0), sigma=7.0) / np.maximum(w_ns, 1e-6)
                    tz_despike = np.where(col_sat & ((tz_inp - tz_despike) >= 2.0), tz_inp, tz_despike)
            tz_med19 = sndi.median_filter(tz_despike, size=19, mode="nearest")
            pimple_th = 4.5 if is_smooth_dome else 7.5
            tz_despike = np.where((tz_med19 - tz_despike) >= pimple_th, tz_med19, tz_despike)

        sigma_roof = 1.3 if is_smooth_dome else 1.0
        num = sndi.gaussian_filter(np.where(col_2d, tz_despike, 0.0), sigma=sigma_roof)
        den = sndi.gaussian_filter(col_2d.astype(np.float32), sigma=sigma_roof)
        top_map = np.where(col_2d, num / np.maximum(den, 1e-6), agar_z)
        top_map = np.minimum(top_map, agar_z - 1.25).astype(np.float32)
        bot_map = agar_z.copy()
        smooth_iters = 6 if is_smooth_dome else 4

    binary_mask = (
        col_2d[:, :, None]
        & (zg >= top_map[:, :, None])
        & (zg <= bot_map[:, :, None])
    ).astype(np.uint8)

    mesh = oc.build_heightfield_solid_mesh(
        col_2d, top_map, bot_map, agar_z, nz, eff_spacing, smooth_iters=smooth_iters
    )
    features_df = oc.extract_colony_features(
        binary_mask, agar_z,
        xy_step=xy_step, z_step=z_step, z_top=z_top, full_z_voxels=full_z,
        spacing_um=spacing_um, min_area_sub=25,
    )

    if mesh is None or features_df.empty:
        return {
            "status": "empty_or_bare_agar",
            "regime": regime,
            "pipeline": "domes",
            "binary_mask": np.zeros((nx, ny, nz), dtype=np.uint8),
            "agar_z": agar_z,
            "mesh": None,
            "features_df": empty_df,
            "v_clean": v_clean,
        }

    return {
        "status": "ok",
        "regime": regime,
        "pipeline": "domes",
        "binary_mask": binary_mask,
        "agar_z": agar_z,
        "mesh": mesh,
        "features_df": features_df,
        "v_clean": v_clean,
    }


def process_dome_file(
    dcm_path: str,
    save_html: bool = True,
    save_csv: bool = True,
    remove_stale_html_if_empty: bool = True,
) -> dict:
    """Runs Pipeline 1 end-to-end on one OCT DICOM or B-scan folder and writes .csv + .html."""
    t0 = time.time()
    meta = oc.parse_oct_path_meta(dcm_path)
    vol, vol_info = oc.load_oct_volume_with_meta(dcm_path)
    res = segment_dome_volume(vol, species_lower=meta["species_lower"], vol_info=vol_info)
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
        print("Usage: python pipeline_domes.py <path_to_dcm_or_bscan_folder>")
        sys.exit(1)
    out = process_dome_file(sys.argv[1])
    n_col = len(out["features_df"])
    pts = out["mesh"].n_points if out["mesh"] is not None else 0
    print(f"[DOMES] {out['meta']['rel_label']} | status={out['status']} ({out['regime']}) | colonies={n_col} | mesh_pts={pts:,} | {out['elapsed_s']:.1f}s")
