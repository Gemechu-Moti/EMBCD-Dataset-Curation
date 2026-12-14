#!/usr/bin/env python3
"""
Core Script 2: DICOM Intensity Windowing & Aspect-Preserving 16-Bit PNG Standardization.

Standardizes all DICOM pixel arrays using embedded WindowCenter/WindowWidth tags
(with min-max fallback), preserves anatomical aspect ratio via zero-padding,
resizes to 224 x 224 pixels, and exports lossless 16-bit (uint16) PNG files
together with spatial DICOM metadata.

Refactored from:
  - common/dicom_to_png_convertor_folder.py
  - mri/mri_collect_images_in_sub_folder_together.py
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import pydicom


def apply_window_and_normalize_16bit(pixel_array: np.ndarray, ds: pydicom.Dataset) -> np.ndarray:
    """Apply DICOM VOI LUT windowing (or min-max scaling) and map to uint16 [0, 65535]."""
    arr = pixel_array.astype(np.float32)

    # Apply RescaleSlope / RescaleIntercept if present
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    arr = arr * slope + intercept

    try:
        wc = ds.WindowCenter
        ww = ds.WindowWidth
        if isinstance(wc, pydicom.multival.MultiValue):
            wc = float(wc[0])
        else:
            wc = float(wc)
        if isinstance(ww, pydicom.multival.MultiValue):
            ww = float(ww[0])
        else:
            ww = float(ww)
        min_val = wc - ww / 2.0
        max_val = wc + ww / 2.0
        arr = np.clip(arr, min_val, max_val)
    except Exception:
        min_val = float(np.min(arr))
        max_val = float(np.max(arr))

    denom = max_val - min_val
    if denom <= 1e-6:
        norm = np.zeros_like(arr, dtype=np.float32)
    else:
        norm = np.clip((arr - min_val) / denom, 0.0, 1.0)

    # Invert MONOCHROME1 so dense tissue / lesions remain bright
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        norm = 1.0 - norm

    return np.round(norm * 65535.0).astype(np.uint16)


def resize_preserve_aspect_ratio(image: np.ndarray, target_size: int = 224) -> Tuple[np.ndarray, Dict[str, float]]:
    """Resize image preserving aspect ratio with symmetric zero-padding to target_size x target_size."""
    h, w = image.shape[:2]
    scale = target_size / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)

    pad_top = (target_size - new_h) // 2
    pad_bottom = target_size - new_h - pad_top
    pad_left = (target_size - new_w) // 2
    pad_right = target_size - new_w - pad_left

    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=0,
    )
    transform_meta = {
        "orig_height": h,
        "orig_width": w,
        "scale": round(scale, 6),
        "pad_top": pad_top,
        "pad_left": pad_left,
    }
    return padded, transform_meta


def extract_spatial_metadata(ds: pydicom.Dataset) -> Dict[str, object]:
    """Extract DICOM geometric metadata required for downstream spatial audit."""
    ps = getattr(ds, "PixelSpacing", None)
    ipp = getattr(ds, "ImagePositionPatient", None)
    return {
        "pixel_spacing_row": float(ps[0]) if ps and len(ps) >= 2 else None,
        "pixel_spacing_col": float(ps[1]) if ps and len(ps) >= 2 else None,
        "slice_thickness": float(getattr(ds, "SliceThickness", 0.0)) if hasattr(ds, "SliceThickness") else None,
        "slice_location": float(getattr(ds, "SliceLocation", 0.0)) if hasattr(ds, "SliceLocation") else None,
        "ipp_z": float(ipp[2]) if ipp and len(ipp) >= 3 else None,
    }


def convert_folder(input_dir: Path, output_dir: Path, target_size: int = 224) -> pd.DataFrame:
    """Recursively convert DICOM files into standardized 16-bit PNGs and log spatial metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_rows: List[Dict[str, object]] = []

    for root, _, files in os.walk(input_dir):
        for fname in sorted(files):
            if not fname.lower().endswith(".dcm"):
                continue
            dcm_path = Path(root) / fname
            rel_dir = dcm_path.parent.relative_to(input_dir)
            out_subdir = output_dir / rel_dir
            out_subdir.mkdir(parents=True, exist_ok=True)

            png_name = dcm_path.stem + ".png"
            png_path = out_subdir / png_name

            try:
                ds = pydicom.dcmread(str(dcm_path), force=True)
                if "PixelData" not in ds:
                    continue
                px = ds.pixel_array
                if px.ndim == 3 and px.shape[-1] in (3, 4):
                    px = cv2.cvtColor(px, cv2.COLOR_RGB2GRAY)
                elif px.ndim == 3:
                    px = px[px.shape[0] // 2]

                img_16 = apply_window_and_normalize_16bit(px, ds)
                standardized, t_meta = resize_preserve_aspect_ratio(img_16, target_size=target_size)
                cv2.imwrite(str(png_path), standardized)

                metadata_rows.append({
                    "file_name": str(rel_dir / png_name),
                    "patient_id": str(ds.get("PatientID", "")),
                    "modality": str(ds.get("Modality", "")),
                    **t_meta,
                    **extract_spatial_metadata(ds),
                })
            except Exception as exc:
                metadata_rows.append({
                    "file_name": str(rel_dir / png_name),
                    "error": str(exc),
                })

    return pd.DataFrame(metadata_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert EMBCD DICOMs to 224x224 16-bit PNGs")
    parser.add_argument("--input-dir", type=Path, required=True, help="Input directory of anonymized DICOMs")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for 16-bit PNGs")
    parser.add_argument("--metadata-csv", type=Path, default=None, help="Optional CSV path for spatial metadata")
    parser.add_argument("--size", type=int, default=224, help="Target square PNG resolution (default: 224)")
    args = parser.parse_args()

    df = convert_folder(args.input_dir, args.output_dir, target_size=args.size)
    if args.metadata_csv:
        args.metadata_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.metadata_csv, index=False)
    print(f"Standardized {len(df)} images to {args.size}x{args.size} 16-bit PNGs.")


if __name__ == "__main__":
    main()
