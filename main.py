"""
Unified OCT 3D Colony Reconstruction & Feature Extraction Orchestrator.

Routes each OCT DICOM volume to the appropriate specialized 2x-resolution pipeline:
  - Pipeline 1 (pipeline_domes.py):     Bacterial & yeast domes, micro-colonies,
                                        streaks, undulating biofilms, and bare-agar controls.
  - Pipeline 2 (pipeline_filaments.py): High-resolution 3D filamentous & hyphal molds
                                        (Afla, Afum, Trub) using sub-voxel isosurfaces.

Outputs (per scan in its OCT subfolder):
  - <dcm_stem>.csv   Exact 22-column en-face/3D feature table in native 512x512x1024 px & um/mm.
  - <dcm_stem>.html  Interactive 3D PyVista/Trame mesh (skipped & stale HTML removed if bare agar).

Master output (at OCT root):
  - all_colonies_features.csv  Combined table covering every scan (including flagged empty plates).

Usage:
  python main.py                        # Process all .dcm volumes under ../OCT
  python main.py <path_to_dcm>          # Process a single volume
  python main.py --self-check           # Run fast synthetic unit checks on core & both pipelines
"""

import argparse
import glob
import os
import tempfile
import time
import numpy as np
import pandas as pd
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset

import oct_core as oc
import pipeline_domes as pdome
import pipeline_filaments as pfil


def choose_pipeline(
    vol_crop: np.ndarray,
    z_score: np.ndarray | None = None,
    override: str = "auto",
) -> str:
    """Auto-detects dome vs. filament morphology on every scan regardless of species folder name."""
    if override in ("domes", "filaments"):
        return override
    return oc.classify_colony_morphology(vol_crop, z_score=z_score)


def process_single_scan(
    dcm_path: str,
    pipeline_override: str = "auto",
    save_html: bool = True,
    save_csv: bool = True,
    remove_stale_html_if_empty: bool = True,
    output_suffix: str = "",
) -> dict:
    t0 = time.time()
    meta = oc.parse_oct_path_meta(dcm_path)
    vol, vol_info = oc.load_oct_volume_with_meta(dcm_path)
    v_clean, z_score = oc.normalize_oct_volume(vol)
    pipe = choose_pipeline(vol, z_score=z_score, override=pipeline_override)

    if pipe == "filaments":
        res = pfil.segment_filament_volume(vol, vol_info=vol_info, v_clean=v_clean, z_score=z_score)
    else:
        res = pdome.segment_dome_volume(
            vol, species_lower=meta["species_lower"], vol_info=vol_info, v_clean=v_clean, z_score=z_score
        )
    res["meta"] = meta
    res["vol_info"] = vol_info

    csv_path = os.path.join(meta["folder"], f"{meta['stem']}{output_suffix}.csv")
    html_path = os.path.join(meta["folder"], f"{meta['stem']}{output_suffix}.html")
    if save_csv:
        res["features_df"].to_csv(csv_path, index=False)
        res["csv_path"] = csv_path
    if save_html:
        if res["status"] == "ok" and res["mesh"] is not None:
            title = f"{meta['species']} ({res['regime']}) Elevation (um)"
            oc.save_interactive_html(res["mesh"], html_path, title=title)
            res["html_path"] = html_path
        else:
            agar_mesh = oc.build_bare_agar_mesh(
                vol,
                z_score=z_score,
                xy_step=vol_info["xy_step"],
                z_step=vol_info["z_step"],
                spacing_um=vol_info["spacing_um"],
            )
            if agar_mesh is not None:
                oc.save_interactive_html(
                    agar_mesh,
                    html_path,
                    title=f"{meta['species']} (Bare Agar) Surface Elevation (um)",
                    zscale=4.0,
                )
                res["mesh"] = agar_mesh
                res["html_path"] = html_path
            elif remove_stale_html_if_empty and os.path.exists(html_path):
                os.remove(html_path)
                res["html_path"] = None
            else:
                res["html_path"] = None

    res["elapsed_s"] = time.time() - t0
    return res


def _master_rows_for_result(res: dict) -> list[dict]:
    meta = res["meta"]
    prefix = {
        "species": meta["species"],
        "dish": meta["dish"],
        "date": meta["date"],
        "dcm_file": meta["dcm_file"],
        "pipeline": res["pipeline"],
        "status": res["status"],
    }
    df = res["features_df"]
    if df.empty:
        row = dict(prefix)
        for col in oc.CSV_COLUMNS:
            row[col] = 0 if col in ("colony_id", "area_pixels", "apex_Z_px") else 0.0
        return [row]
    return [{**prefix, **rec} for rec in df.to_dict(orient="records")]


def process_all_oct_scans(
    oct_root: str = os.path.join("..", "OCT"),
    pipeline_override: str = "auto",
    save_html: bool = True,
    save_csv: bool = True,
    output_suffix: str = "",
) -> pd.DataFrame:
    oct_root = os.path.abspath(oct_root)
    dcm_files = sorted(glob.glob(os.path.join(oct_root, "**", "*.dcm"), recursive=True))
    if not dcm_files:
        raise FileNotFoundError(f"No .dcm files found under {oct_root}")

    master_rows: list[dict] = []
    n_ok = 0
    n_empty = 0
    t_start = time.time()

    print(f"Found {len(dcm_files)} OCT DICOM volumes under {oct_root}")
    print("=" * 92)

    for idx, dcm_path in enumerate(dcm_files, start=1):
        res = process_single_scan(
            dcm_path,
            pipeline_override=pipeline_override,
            save_html=save_html,
            save_csv=save_csv,
            output_suffix=output_suffix,
        )
        master_rows.extend(_master_rows_for_result(res))

        meta = res["meta"]
        df = res["features_df"]
        n_col = len(df)
        hmax = float(df["colony_height_um"].max()) if n_col else 0.0
        pts = res["mesh"].n_points if res["mesh"] is not None else 0

        if res["status"] == "ok":
            n_ok += 1
            out_note = f"{os.path.basename(res.get('html_path') or '')} ({pts:,} pts)"
        else:
            n_empty += 1
            out_note = "SKIPPED (empty/bare agar)"

        print(
            f"[{idx:02d}/{len(dcm_files):02d}] [{res['pipeline'][:3].upper()}:{res['regime']:<12}] "
            f"{meta['date']}/{meta['dcm_file']:<30s} N={n_col:2d} H={hmax:5.1f}um -> {out_note} ({res['elapsed_s']:.1f}s)"
        )

    master_df = pd.DataFrame(master_rows, columns=oc.MASTER_CSV_COLUMNS)
    master_csv = os.path.join(oct_root, f"all_colonies_features{output_suffix}.csv")
    if save_csv:
        master_df.to_csv(master_csv, index=False)

    print("=" * 92)
    print(
        f"Done in {time.time() - t_start:.1f}s | Reconstructed: {n_ok} | "
        f"Empty/Bare-Agar Skipped: {n_empty} | Master CSV: {master_csv}"
    )
    return master_df


def run_self_check():
    """Fast synthetic unit check covering bare agar, smooth dome, aerial filaments, and native CSV math."""
    rng = np.random.default_rng(42)
    nx, ny, nz = 128, 128, 160
    xx, yy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    zg = np.arange(nz)[None, None, :]

    def make_agar_vol():
        vol = rng.normal(9000.0, 450.0, size=(nx, ny, nz)).astype(np.float32)
        agar = 110.0 + 0.04 * (xx - 64.0)
        vol += 22000.0 * np.exp(-0.5 * ((zg - agar[:, :, None]) / 1.8) ** 2)
        return np.clip(vol, 0, 65535).astype(np.uint16), agar

    # 1. Bare agar must return 0 colonies & no mesh
    vol_bare, _ = make_agar_vol()
    r_bare = pdome.segment_dome_volume(vol_bare, species_lower="ctro")
    assert r_bare["status"] == "empty_or_bare_agar" and r_bare["mesh"] is None and r_bare["features_df"].empty, \
        f"Expected empty bare agar, got {r_bare['status']}"

    # 2. Synthetic smooth dome: native pixel scaling & height accuracy
    vol_dome, agar = make_agar_vol()
    r2 = (xx - 64.0) ** 2 + (yy - 64.0) ** 2
    dome_h = np.maximum(0.0, 26.0 * (1.0 - r2 / (22.0 ** 2)))
    in_dome = (zg >= (agar - dome_h)[:, :, None]) & (zg <= agar[:, :, None]) & (dome_h[:, :, None] > 1.0)
    vol_dome = np.where(in_dome, np.clip(vol_dome.astype(np.float32) + 14000.0, 0, 65535), vol_dome).astype(np.uint16)
    r_dome = pdome.segment_dome_volume(vol_dome, species_lower="ckru", xy_step=2, z_step=2)
    assert r_dome["status"] == "ok" and len(r_dome["features_df"]) == 1, f"Expected 1 dome, got {len(r_dome['features_df'])}"
    row = r_dome["features_df"].iloc[0]
    assert list(r_dome["features_df"].columns) == oc.CSV_COLUMNS
    assert abs(row["area_um2"] - row["area_pixels"] * oc.SPACING_UM[0] * oc.SPACING_UM[1]) < 1.0
    assert 50.0 <= row["colony_height_um"] <= 95.0, f"Unexpected dome height: {row['colony_height_um']} um"
    assert 0 <= row["apex_Z_px"] < oc.NATIVE_SHAPE[2]

    # 3. Synthetic aerial stalks: species-free auto-router + Pipeline 2 must capture anchored stalks and ignore dust
    vol_mold, agar = make_agar_vol()
    for sx in range(24, 108, 12):
        for sy in range(24, 108, 12):
            h_stalk = 26.0 + float((sx * 7 + sy * 13) % 18)
            stalk = (((xx - sx) ** 2 + (yy - sy) ** 2 <= 9.0)[:, :, None]) & (zg >= (agar - h_stalk)[:, :, None]) & (zg <= agar[:, :, None])
            vol_mold = np.where(stalk, np.clip(vol_mold.astype(np.float32) + 16000.0, 0, 65535), vol_mold).astype(np.uint16)
    # Add an unanchored airborne dust speck high in air (must be rejected!)
    speck = (((xx - 12) ** 2 + (yy - 12) ** 2 <= 4.0)[:, :, None]) & (zg >= 12) & (zg <= 18)
    vol_mold = np.where(speck, 35000, vol_mold).astype(np.uint16)
    assert choose_pipeline(vol_dome) == "domes", "Smooth dome misrouted by morphology auto-detector!"
    assert choose_pipeline(vol_mold) == "filaments", "Aerial stalks misrouted by morphology auto-detector!"
    r_mold = pfil.segment_filament_volume(vol_mold, xy_step=2, z_step=2)
    assert r_mold["status"] == "ok" and r_mold["mesh"] is not None
    assert r_mold["features_df"]["colony_height_um"].max() < 160.0, "Airborne speck was not filtered out!"

    # 4. Auto Z-band on deep agar (Z=820 out of 1024, beyond old fixed Z_CROP_BOTTOM=652)
    deep_sample = rng.normal(9000.0, 400.0, size=(32, 1024, 32)).astype(np.float32)
    z_ax = np.arange(1024, dtype=np.float32)[None, :, None]
    deep_sample += 22000.0 * np.exp(-0.5 * ((z_ax - 820.0) / 4.0) ** 2)
    deep_sample[:, :10, :] = 45000.0  # upper DC artifact
    zt_d, zb_d = oc.auto_locate_z_band(deep_sample, 1024)
    assert zt_d >= 16 and zt_d < 740 and zb_d >= 900, f"Auto Z-band missed deep agar at Z=820: [{zt_d}, {zb_d}]"

    # 5. Dynamic DICOM shape & spacing reading on custom-dimension synthetic DICOM
    with tempfile.TemporaryDirectory() as td:
        dcm_tmp = os.path.join(td, "custom.dcm")
        fm = FileMetaDataset()
        fm.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
        fm.MediaStorageSOPClassUID = pydicom.uid.SecondaryCaptureImageStorage
        fm.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
        ds = FileDataset(dcm_tmp, {}, file_meta=fm, preamble=b"\0" * 128)
        ds.NumberOfFrames = 64
        ds.Rows = 256
        ds.Columns = 80
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.PixelSpacing = [0.005, 0.008]  # dZ=5.0 um, dY=8.0 um
        ds.SliceThickness = 0.012         # dX=12.0 um
        arr_tmp = np.full((64, 256, 80), 8000, dtype=np.uint16)
        arr_tmp[:, 170:182, :] = 32000
        ds.PixelData = arr_tmp.tobytes()
        ds.save_as(dcm_tmp, write_like_original=False)

        v_dyn, info_dyn = oc.load_oct_volume_with_meta(dcm_tmp, xy_step=2, z_step=2)
        assert info_dyn["native_shape"] == (64, 80, 256), f"Bad native shape: {info_dyn}"
        assert info_dyn["spacing_um"] == (12.0, 8.0, 5.0), f"Bad spacing_um: {info_dyn}"
        assert v_dyn.shape[0] == 32 and v_dyn.shape[1] == 40
        assert info_dyn["z_top"] < 170 and info_dyn["z_bottom"] > 182
    print("[SELF-CHECK PASSED] Morphology auto-routing, deep auto Z-band, dynamic DICOM shape/spacing, and both pipelines verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OCT 3D Colony Reconstruction & Feature Extraction")
    parser.add_argument("target", nargs="?", default=None, help="Optional single .dcm file or B-scan folder")
    parser.add_argument("--oct-root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "OCT"))
    parser.add_argument("--pipeline", choices=("auto", "domes", "filaments"), default="auto")
    parser.add_argument("--no-html", action="store_true", help="Skip HTML export (CSV only)")
    parser.add_argument("--suffix", default="", help="Optional filename suffix (e.g. _v2) to keep old outputs intact")
    parser.add_argument("--self-check", action="store_true", help="Run synthetic unit self-check and exit")
    args = parser.parse_args()

    if args.self_check:
        run_self_check()
    elif args.target:
        res = process_single_scan(
            args.target,
            pipeline_override=args.pipeline,
            save_html=not args.no_html,
            output_suffix=args.suffix,
        )
        n_col = len(res["features_df"])
        pts = res["mesh"].n_points if res["mesh"] is not None else 0
        print(f"[{res['pipeline'].upper()}] {res['meta']['rel_label']} | {res['status']} ({res['regime']}) | N={n_col} | pts={pts:,} | {res['elapsed_s']:.1f}s")
    else:
        process_all_oct_scans(
            args.oct_root,
            pipeline_override=args.pipeline,
            save_html=not args.no_html,
            output_suffix=args.suffix,
        )
