#!/usr/bin/env python3
"""
Core Script 3: Multiparametric 3D MRI Euler Rigid Registration & Mutual Information QC.

Excludes localizer series, spatially aligns Pre-T1, T2_FATSAT, and ADC stacks onto the
T1-contrast-enhanced (T1CE) reference volume using 3D Euler rigid registration
(MeanSquares similarity, RegularStepGradientDescent, Linear interpolation), and
verifies alignment via 2D/3D Mutual Information across both nested sequence folders
and flat standardized PNG archives.

Consolidates:
  - mri/mri_check_image_alignment_for_registration.py
  - mri/mri_check_image_alignment_for_registration_folder_structure_wise.py
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk


LOCALIZER_KEYWORDS = ("localizer", "scout", "survey", "3-plane", "calibration")


def is_localizer_series(series_dir: Path) -> bool:
    """Detect localizer/scout series by folder name or DICOM SeriesDescription."""
    if any(k in series_dir.name.lower() for k in LOCALIZER_KEYWORDS):
        return True
    dcm_files = sorted(series_dir.glob("*.dcm"))
    if not dcm_files:
        return True
    try:
        ds = pydicom.dcmread(str(dcm_files[0]), stop_before_pixels=True)
        desc = str(getattr(ds, "SeriesDescription", "")).lower()
        img_type = " ".join(str(x).lower() for x in getattr(ds, "ImageType", []))
        return any(k in desc or k in img_type for k in LOCALIZER_KEYWORDS)
    except Exception:
        return False


def load_dicom_volume(series_dir: Path) -> Optional[sitk.Image]:
    """Read a valid 3D DICOM slice stack via SimpleITK ImageSeriesReader."""
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(str(series_dir))
    if len(dicom_names) < 3:
        return None
    reader.SetFileNames(dicom_names)
    img = reader.Execute()
    return sitk.Cast(img, sitk.sitkFloat32)


def register_moving_to_t1ce(fixed_img: sitk.Image, moving_img: sitk.Image) -> Tuple[sitk.Image, float]:
    """Perform 3D Euler rigid registration with MeanSquares metric and RegularStepGradientDescent."""
    initial_transform = sitk.CenteredTransformInitializer(
        fixed_img,
        moving_img,
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMeanSquares()
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0,
        minStep=1e-4,
        numberOfIterations=200,
        gradientMagnitudeTolerance=1e-6,
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetInitialTransform(initial_transform, inPlace=False)
    reg.SetInterpolator(sitk.sitkLinear)

    final_transform = reg.Execute(fixed_img, moving_img)
    resampled = sitk.Resample(
        moving_img,
        fixed_img,
        final_transform,
        sitk.sitkLinear,
        0.0,
        moving_img.GetPixelID(),
    )
    return resampled, float(reg.GetMetricValue())


def compute_mutual_information_2d(img_a: np.ndarray, img_b: np.ndarray, bins: int = 64) -> float:
    """Compute normalized 2D histogram Mutual Information between two slices."""
    if img_a.shape != img_b.shape:
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]))
    hgram, _, _ = np.histogram2d(img_a.ravel(), img_b.ravel(), bins=bins)
    pxy = hgram / (float(np.sum(hgram)) + 1e-12)
    px = np.sum(pxy, axis=1)
    py = np.sum(pxy, axis=0)
    px_py = px[:, None] * py[None, :]
    nz = pxy > 0
    return float(np.sum(pxy[nz] * np.log(pxy[nz] / (px_py[nz] + 1e-12))))


def _parse_flat_mri_filename(fname: str) -> Tuple[str, str, str]:
    """Extract (modality_pid, canonical_sequence, plane) from standardized EMBCD MRI PNG filenames."""
    upper = fname.upper()
    parts = fname.split("_")
    pid = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 and parts[0].upper() == "MRI" else parts[0]

    if "T1CE" in upper or "DCE" in upper:
        seq = "T1CE"
    elif "T2" in upper:
        seq = "T2_FATSAT"
    elif "ADC" in upper or "DWI" in upper:
        seq = "ADC"
    elif "PRE" in upper or (len(parts) >= 3 and parts[2].upper() == "T1"):
        seq = "PRE-T1"
    else:
        seq = parts[2].upper() if len(parts) >= 3 else "UNKNOWN"

    if "AXIAL" in upper:
        plane = "AXIAL"
    elif "SAGITTAL" in upper:
        plane = "SAGITTAL"
    elif "CORONAL" in upper:
        plane = "CORONAL"
    else:
        plane = "DEFAULT"

    return pid, seq, plane


def verify_png_folder_mi(registered_root: Path, mi_threshold: float = 0.20) -> pd.DataFrame:
    """Verify slice-level Mutual Information across nested OR flat registered PNG folders."""
    records: List[Dict[str, object]] = []
    patient_dirs = [d for d in sorted(registered_root.iterdir()) if d.is_dir()]

    # Case 1: Flat images/ directory (e.g., MRI_PID0214_T1CE_Post-contrast_Axial_IMG16971.png)
    if not patient_dirs:
        grouped: Dict[Tuple[str, str], Dict[str, List[Path]]] = {}
        for p in sorted(registered_root.glob("*.png")):
            pid, seq, plane = _parse_flat_mri_filename(p.name)
            grouped.setdefault((pid, plane), {}).setdefault(seq, []).append(p)

        for (pid, plane), seq_map in sorted(grouped.items()):
            ref_key = next((k for k in ("T1CE", "T1_CE", "DCE") if k in seq_map and seq_map[k]), None)
            if not ref_key:
                continue
            ref_files = seq_map[ref_key]
            for seq_name, mov_files in seq_map.items():
                if seq_name == ref_key:
                    continue
                for idx, mov_path in enumerate(mov_files):
                    fixed_path = ref_files[min(idx, len(ref_files) - 1)]
                    fixed_arr = cv2.imread(str(fixed_path), cv2.IMREAD_UNCHANGED)
                    mov_arr = cv2.imread(str(mov_path), cv2.IMREAD_UNCHANGED)
                    if fixed_arr is None or mov_arr is None:
                        continue
                    mi = compute_mutual_information_2d(fixed_arr, mov_arr)
                    records.append({
                        "modality_pid": pid,
                        "plane": plane,
                        "reference_sequence": ref_key,
                        "compared_sequence": seq_name,
                        "reference_image": fixed_path.name,
                        "compared_image": mov_path.name,
                        "mutual_information": round(mi, 4),
                        "alignment_status": "Aligned" if mi >= mi_threshold else "Review",
                    })
        return pd.DataFrame(records)

    # Case 2: Nested patient_dir/sequence_dir/*.png hierarchy
    for patient_dir in patient_dirs:
        seq_map = {
            d.name.upper(): sorted(d.glob("*.png"))
            for d in patient_dir.iterdir()
            if d.is_dir()
        }
        ref_key = next((k for k in ("T1CE", "T1_CE", "DCE") if k in seq_map and seq_map[k]), None)
        if not ref_key:
            continue

        ref_files = seq_map[ref_key]
        for seq_name, mov_files in seq_map.items():
            if seq_name == ref_key:
                continue
            for idx, mov_path in enumerate(mov_files):
                fixed_path = ref_files[min(idx, len(ref_files) - 1)]
                fixed_arr = cv2.imread(str(fixed_path), cv2.IMREAD_UNCHANGED)
                mov_arr = cv2.imread(str(mov_path), cv2.IMREAD_UNCHANGED)
                if fixed_arr is None or mov_arr is None:
                    continue
                mi = compute_mutual_information_2d(fixed_arr, mov_arr)
                records.append({
                    "modality_pid": patient_dir.name,
                    "plane": "DEFAULT",
                    "reference_sequence": ref_key,
                    "compared_sequence": seq_name,
                    "reference_image": fixed_path.name,
                    "compared_image": mov_path.name,
                    "mutual_information": round(mi, 4),
                    "alignment_status": "Aligned" if mi >= mi_threshold else "Review",
                })
    return pd.DataFrame(records)


def run_dicom_registration(mri_root: Path, output_root: Path) -> pd.DataFrame:
    """Register all non-localizer sequences to T1CE for every MRI study folder."""
    output_root.mkdir(parents=True, exist_ok=True)
    logs: List[Dict[str, object]] = []

    for study_dir in sorted(mri_root.iterdir()):
        if not study_dir.is_dir():
            continue
        seq_dirs = {
            d.name.upper(): d
            for d in study_dir.iterdir()
            if d.is_dir() and not is_localizer_series(d)
        }
        ref_key = next((k for k in ("T1CE", "T1_CE", "DCE") if k in seq_dirs), None)
        if not ref_key:
            continue

        fixed_vol = load_dicom_volume(seq_dirs[ref_key])
        if fixed_vol is None:
            continue

        out_study = output_root / study_dir.name
        out_study.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(fixed_vol, str(out_study / f"{ref_key}.nii.gz"))

        for seq_name, s_dir in seq_dirs.items():
            if seq_name == ref_key:
                continue
            moving_vol = load_dicom_volume(s_dir)
            if moving_vol is None:
                continue
            reg_vol, final_msq = register_moving_to_t1ce(fixed_vol, moving_vol)
            sitk.WriteImage(reg_vol, str(out_study / f"{seq_name}_registered.nii.gz"))

            mid_z = fixed_vol.GetSize()[2] // 2
            f_slice = sitk.GetArrayViewFromImage(fixed_vol)[mid_z]
            m_slice = sitk.GetArrayViewFromImage(reg_vol)[mid_z]
            mi_val = compute_mutual_information_2d(f_slice, m_slice)

            logs.append({
                "modality_pid": study_dir.name,
                "reference_sequence": ref_key,
                "moving_sequence": seq_name,
                "mean_squares_metric": round(final_msq, 4),
                "mid_slice_mutual_information": round(mi_val, 4),
            })

    return pd.DataFrame(logs)


def main() -> None:
    parser = argparse.ArgumentParser(description="EMBCD 3D MRI Euler Registration & MI Verification")
    parser.add_argument("--mode", choices=["register-dicom", "verify-png-mi"], default="verify-png-mi")
    parser.add_argument("--input-root", type=Path, required=True, help="MRI study root folder")
    parser.add_argument("--output-root", type=Path, default=None, help="Output folder for registered volumes")
    parser.add_argument("--report-csv", type=Path, required=True, help="Path to write alignment/MI CSV report")
    parser.add_argument("--mi-threshold", type=float, default=0.20, help="Mutual information acceptance threshold")
    args = parser.parse_args()

    if args.mode == "register-dicom":
        if args.output_root is None:
            raise ValueError("--output-root is required when --mode register-dicom")
        df = run_dicom_registration(args.input_root, args.output_root)
    else:
        df = verify_png_folder_mi(args.input_root, mi_threshold=args.mi_threshold)

    args.report_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.report_csv, index=False)
    print(f"MRI registration/QC complete ({len(df)} records). Saved to: {args.report_csv}")


if __name__ == "__main__":
    main()
