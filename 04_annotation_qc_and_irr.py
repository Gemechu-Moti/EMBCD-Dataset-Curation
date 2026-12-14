#!/usr/bin/env python3
"""
Core Script 4: CVAT XML Annotation Parsing, SSIM Cross-Sequence ROI Propagation,
Inter-Rater Reliability (Cohen's kappa & IoU), and Data Dictionary QC.

Consolidates:
  - common/draw_annotation_area_from_xml.py
  - common/convert_xml_annotation_to_xlsx.py
  - common/from_excel_to_roi_excel.py
  - mri/mri_roi_propagation_draw_box_to_other_sequence_handle_missing.py
  - mammo/mammo_.py & mammo/mammo_Verify_Image_Label _Alignment.py
  - ult/uls_check_numeric.py & ult/ult_Verify_Image_Label _Alignment.py
  - mri/mri_Verify_Image_Label _Alignment.py
"""

import argparse
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import cohen_kappa_score


def parse_cvat_xml(xml_path: Path) -> pd.DataFrame:
    """Convert CVAT XML bounding-box annotations to canonical (roi_x, roi_y, roi_width, roi_height) table."""
    tree = ET.parse(str(xml_path))
    root = tree.getroot()
    rows: List[Dict[str, object]] = []

    for image_tag in root.findall("image"):
        img_name = image_tag.attrib["name"]
        boxes = image_tag.findall("box")
        if not boxes:
            rows.append({
                "file_name": img_name,
                "label": "not_applicable",
                "roi_x": "not_applicable",
                "roi_y": "not_applicable",
                "roi_width": "not_applicable",
                "roi_height": "not_applicable",
            })
            continue

        for box in boxes:
            xtl = float(box.attrib["xtl"])
            ytl = float(box.attrib["ytl"])
            xbr = float(box.attrib["xbr"])
            ybr = float(box.attrib["ybr"])
            rows.append({
                "file_name": img_name,
                "label": box.attrib.get("label", "not_reported").strip().lower(),
                "roi_x": round(xtl, 2),
                "roi_y": round(ytl, 2),
                "roi_width": round(max(0.0, xbr - xtl), 2),
                "roi_height": round(max(0.0, ybr - ytl), 2),
            })

    return pd.DataFrame(rows)


def compute_box_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    """Compute Intersection-over-Union (IoU) for two (x, y, w, h) bounding boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
    union_area = aw * ah + bw * bh - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def compute_inter_rater_reliability(rater1_csv: Path, rater2_csv: Path) -> Dict[str, float]:
    """Compute unweighted Cohen's kappa, quadratic weighted kappa, and mean ROI IoU."""
    df1 = pd.read_csv(rater1_csv).sort_values("file_name").reset_index(drop=True)
    df2 = pd.read_csv(rater2_csv).sort_values("file_name").reset_index(drop=True)
    merged = pd.merge(df1, df2, on="file_name", suffixes=("_r1", "_r2"))

    unweighted_k = float(cohen_kappa_score(merged["birads_r1"].astype(str), merged["birads_r2"].astype(str)))
    weighted_k = float(
        cohen_kappa_score(
            pd.to_numeric(merged["birads_r1"], errors="coerce").fillna(0).astype(int),
            pd.to_numeric(merged["birads_r2"], errors="coerce").fillna(0).astype(int),
            weights="quadratic",
        )
    )

    ious: List[float] = []
    for _, row in merged.iterrows():
        try:
            b1 = (float(row["roi_x_r1"]), float(row["roi_y_r1"]), float(row["roi_width_r1"]), float(row["roi_height_r1"]))
            b2 = (float(row["roi_x_r2"]), float(row["roi_y_r2"]), float(row["roi_width_r2"]), float(row["roi_height_r2"]))
            if b1[2] > 0 and b1[3] > 0 and b2[2] > 0 and b2[3] > 0:
                ious.append(compute_box_iou(b1, b2))
        except (ValueError, TypeError):
            continue

    return {
        "paired_studies": int(len(merged)),
        "cohen_kappa_unweighted": round(unweighted_k, 4),
        "cohen_kappa_weighted": round(weighted_k, 4),
        "mean_roi_iou": round(float(np.mean(ious)), 4) if ious else float("nan"),
        "std_roi_iou": round(float(np.std(ious)), 4) if ious else float("nan"),
    }


def propagate_mri_rois_via_ssim(t1ce_roi_csv: Path, registered_mri_root: Path) -> pd.DataFrame:
    """Propagate T1CE bounding boxes to registered Pre-T1, T2_FATSAT, and ADC slices via SSIM."""
    df_roi = pd.read_csv(t1ce_roi_csv)
    all_records: List[Dict[str, object]] = []

    for patient_dir in sorted(registered_mri_root.iterdir()):
        if not patient_dir.is_dir():
            continue
        pid = patient_dir.name
        t1ce_dir = patient_dir / "T1CE"
        if not t1ce_dir.is_dir():
            continue

        df_pat = df_roi[df_roi["file_name"].astype(str).str.contains(pid, regex=False)]
        t1ce_imgs: List[Tuple[str, np.ndarray]] = []
        for p in sorted(t1ce_dir.glob("*.png")):
            arr = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if arr is not None:
                t1ce_imgs.append((p.name, arr))

        for seq_dir in sorted(patient_dir.iterdir()):
            if not seq_dir.is_dir():
                continue
            seq = seq_dir.name
            for img_path in sorted(seq_dir.glob("*.png")):
                img_name = img_path.name
                matched_name = img_name

                if seq.upper() != "T1CE":
                    mov_arr = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                    best_score = -1.0
                    for ref_name, ref_arr in t1ce_imgs:
                        ref_resized = cv2.resize(ref_arr, (mov_arr.shape[1], mov_arr.shape[0]))
                        score = float(ssim(mov_arr, ref_resized))
                        if score > best_score:
                            best_score = score
                            matched_name = ref_name

                roi_match = df_pat[df_pat["file_name"].apply(lambda x: os.path.basename(str(x))) == matched_name]
                if len(roi_match) >= 1 and str(roi_match.iloc[0]["roi_x"]) != "not_applicable":
                    r = roi_match.iloc[0]
                    all_records.append({
                        "modality_pid": pid,
                        "sequence": seq,
                        "file_name": img_name,
                        "matched_t1ce": matched_name,
                        "label": r["label"],
                        "roi_x": int(float(r["roi_x"])),
                        "roi_y": int(float(r["roi_y"])),
                        "roi_width": int(float(r["roi_width"])),
                        "roi_height": int(float(r["roi_height"])),
                    })
                else:
                    all_records.append({
                        "modality_pid": pid,
                        "sequence": seq,
                        "file_name": img_name,
                        "matched_t1ce": matched_name,
                        "label": "not_applicable",
                        "roi_x": "not_applicable",
                        "roi_y": "not_applicable",
                        "roi_width": "not_applicable",
                        "roi_height": "not_applicable",
                    })

    return pd.DataFrame(all_records)


def validate_image_label_alignment(labels_df: pd.DataFrame, image_dir: Path) -> pd.DataFrame:
    """Verify 1-to-1 file existence and absence of duplicate annotation keys (file_name [+ breast_side])."""
    existing_files = {p.name.lower() for p in image_dir.rglob("*.png")}
    base_names = labels_df["file_name"].fillna("").apply(lambda x: os.path.basename(str(x)).strip())
    if "breast_side" in labels_df.columns:
        dedup_key = base_names + "::" + labels_df["breast_side"].fillna("single").astype(str).str.strip().str.lower()
    else:
        dedup_key = base_names
    dup_mask = dedup_key.duplicated(keep=False)

    audit_rows: List[Dict[str, object]] = []
    for idx, fname in enumerate(base_names):
        if not fname:
            status = "missing_file_name"
        elif fname.lower() not in existing_files:
            status = "file_not_found"
        elif dup_mask.iloc[idx]:
            status = "duplicate_labels"
        else:
            status = "ok"
        audit_rows.append({"file_name": fname, "alignment_status": status})
    return pd.DataFrame(audit_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="EMBCD Annotation Parsing, IRR & Alignment QC")
    parser.add_argument(
        "--mode",
        choices=["parse-cvat", "compute-irr", "propagate-mri-roi", "alignment-qc"],
        required=True,
    )
    parser.add_argument("--xml-file", type=Path, default=None)
    parser.add_argument("--rater1-csv", type=Path, default=None)
    parser.add_argument("--rater2-csv", type=Path, default=None)
    parser.add_argument("--t1ce-roi-csv", type=Path, default=None)
    parser.add_argument("--mri-root", type=Path, default=None)
    parser.add_argument("--labels-csv", type=Path, default=None)
    parser.add_argument("--image-dir", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "parse-cvat":
        df = parse_cvat_xml(args.xml_file)
    elif args.mode == "compute-irr":
        metrics = compute_inter_rater_reliability(args.rater1_csv, args.rater2_csv)
        df = pd.DataFrame([metrics])
    elif args.mode == "propagate-mri-roi":
        df = propagate_mri_rois_via_ssim(args.t1ce_roi_csv, args.mri_root)
    else:
        labels_df = pd.read_csv(args.labels_csv)
        df = validate_image_label_alignment(labels_df, args.image_dir)

    df.to_csv(args.output_csv, index=False)
    print(f"Annotation QC ({args.mode}) complete. Output saved to: {args.output_csv}")


if __name__ == "__main__":
    main()
