#!/usr/bin/env python3
"""
Core Script 1: DICOM Privacy Scrubbing, SHA-256 Pixel Deduplication & SR Metadata Extraction.

Consolidates:
  - common/anonymize.py
  - common/identify_redunduncy.py
  - common/1_histo.py
  - common/ID_renaming.py
"""

import argparse
import hashlib
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import pydicom
from pydicom.uid import generate_uid


TAGS_TO_REMOVE: List[Tuple[int, int]] = [
    (0x0010, 0x0010),  # PatientName
    (0x0010, 0x0020),  # PatientID (replaced with anonymized hash)
    (0x0010, 0x0030),  # PatientBirthDate
    (0x0010, 0x0040),  # PatientSex
    (0x0008, 0x0080),  # InstitutionName
    (0x0008, 0x0090),  # ReferringPhysicianName
    (0x0008, 0x1010),  # StationName
    (0x0008, 0x1040),  # InstitutionalDepartmentName
    (0x0008, 0x1070),  # OperatorsName
    (0x0010, 0x1000),  # OtherPatientIDs
    (0x0010, 0x1001),  # OtherPatientNames
    (0x0010, 0x2160),  # EthnicGroup
    (0x0010, 0x4000),  # PatientComments
    (0x0008, 0x0020),  # StudyDate
    (0x0008, 0x0030),  # StudyTime
    (0x0008, 0x0050),  # AccessionNumber
    (0x0008, 0x1030),  # StudyDescription
    (0x0008, 0x103E),  # SeriesDescription
]


def compute_pixel_sha256(ds: pydicom.Dataset) -> Optional[str]:
    """Return SHA-256 digest of raw DICOM pixel buffer to detect duplicate images."""
    if "PixelData" not in ds:
        return None
    try:
        return hashlib.sha256(ds.pixel_array.tobytes()).hexdigest()
    except Exception:
        return None


def calculate_age_from_dicom_date(birth_date_str: str, ref_date: Optional[datetime] = None) -> Optional[int]:
    """Compute integer age in years from DICOM YYYYMMDD birth date prior to tag removal."""
    if not birth_date_str:
        return None
    ref = ref_date or datetime.today()
    try:
        dob = datetime.strptime(str(birth_date_str).strip()[:8], "%Y%m%d")
        return ref.year - dob.year - ((ref.month, ref.day) < (dob.month, dob.day))
    except ValueError:
        return None


def infer_menopause_status(age: Optional[int]) -> str:
    """Infer baseline menopausal status when not explicitly documented in clinical intake."""
    if age is None:
        return "not_reported"
    return "postmenopausal" if age >= 50 else "premenopausal"


def extract_sr_text(ds: pydicom.Dataset) -> str:
    """Recursively extract narrative text from DICOM Structured Report (SR) ContentSequence."""
    text_items: List[str] = []

    def _walk(seq) -> None:
        for item in seq:
            if hasattr(item, "TextValue") and item.TextValue:
                text_items.append(str(item.TextValue))
            if hasattr(item, "ContentSequence"):
                _walk(item.ContentSequence)

    if hasattr(ds, "ContentSequence"):
        _walk(ds.ContentSequence)
    elif hasattr(ds, "TextValue") and ds.TextValue:
        text_items.append(str(ds.TextValue))
    return "\n".join(text_items)


def parse_structured_report(text: str) -> Dict[str, Optional[str]]:
    """Extract clinical and imaging descriptors from DICOM SR text."""
    info: Dict[str, Optional[str]] = {
        "sr_birads": None,
        "density_description": None,
        "skin_thickening": "absent",
        "skin_retraction": "absent",
        "nipple_retraction": "absent",
        "architectural_distortion": "absent",
        "asymmetry": "none",
        "mass_shape": None,
        "mass_margins": None,
        "mass_density": None,
        "diagnosis": None,
    }
    for line in text.lower().splitlines():
        if "birads" in line or "bi-rads" in line:
            for tok in re.split(r"[:\s\-]+", line):
                if tok.isdigit() and int(tok) in range(0, 7):
                    info["sr_birads"] = tok
        if "dense" in line or "fatty" in line:
            info["density_description"] = line.strip()
        if "skin thickening" in line:
            info["skin_thickening"] = "present"
        if "skin retraction" in line:
            info["skin_retraction"] = "present"
        if "nipple retraction" in line:
            info["nipple_retraction"] = "present"
        if "architectural distortion" in line:
            info["architectural_distortion"] = "present"
        if "asymmetry" in line:
            info["asymmetry"] = "present"
        if "diagnosis:" in line:
            info["diagnosis"] = line.split(":", 1)[-1].strip()
        if "mass shape:" in line:
            info["mass_shape"] = line.split(":", 1)[-1].strip()
        if "mass margin" in line and ":" in line:
            info["mass_margins"] = line.split(":", 1)[-1].strip()
        if "mass density:" in line:
            info["mass_density"] = line.split(":", 1)[-1].strip()
    return info


def hash_patient_id(raw_pid: str, salt: str) -> str:
    """Create irreversible 12-character hex patient hash for cross-modality linkage."""
    digest = hashlib.sha256(f"{salt}:{raw_pid.strip()}".encode("utf-8")).hexdigest()
    return f"PID_{digest[:12].upper()}"


def process_dicom_tree(
    input_dir: Path,
    output_dir: Path,
    salt: str,
    skip_duplicates: bool = True,
) -> pd.DataFrame:
    """Audit, deduplicate, extract pre-deid metadata, and scrub DICOM files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes: Dict[str, str] = {}
    records: List[Dict[str, object]] = []

    for root, _, files in os.walk(input_dir):
        for fname in sorted(files):
            if not fname.lower().endswith(".dcm"):
                continue
            src_path = Path(root) / fname
            rel_path = src_path.relative_to(input_dir)
            dst_path = output_dir / rel_path
            dst_path.parent.mkdir(parents=True, exist_ok=True)

            try:
                ds = pydicom.dcmread(str(src_path), force=True)
                raw_pid = str(ds.get("PatientID", "UNKNOWN"))
                anon_pid = hash_patient_id(raw_pid, salt)
                age = calculate_age_from_dicom_date(ds.get("PatientBirthDate", ""))
                sex = str(ds.get("PatientSex", "")).strip().lower() or "not_reported"
                modality = str(ds.get("Modality", "")).strip()
                pixel_hash = compute_pixel_sha256(ds)

                is_duplicate = False
                duplicate_of = ""
                if pixel_hash:
                    if pixel_hash in seen_hashes:
                        is_duplicate = True
                        duplicate_of = seen_hashes[pixel_hash]
                    else:
                        seen_hashes[pixel_hash] = str(rel_path)

                sr_fields: Dict[str, Optional[str]] = {}
                if modality == "SR" or "PixelData" not in ds:
                    sr_fields = parse_structured_report(extract_sr_text(ds))

                if not (is_duplicate and skip_duplicates):
                    for tag in TAGS_TO_REMOVE:
                        if tag in ds:
                            del ds[tag]
                    ds.PatientID = anon_pid
                    ds.StudyInstanceUID = generate_uid()
                    ds.SeriesInstanceUID = generate_uid()
                    ds.SOPInstanceUID = generate_uid()
                    ds.save_as(str(dst_path))

                records.append({
                    "relative_path": str(rel_path),
                    "patient_id": anon_pid,
                    "modality": modality,
                    "sex": "female" if sex == "f" else sex,
                    "age": age,
                    "menopause_status": infer_menopause_status(age),
                    "pixel_sha256": pixel_hash or "",
                    "is_duplicate": is_duplicate,
                    "duplicate_of": duplicate_of,
                    "saved": not (is_duplicate and skip_duplicates),
                    **sr_fields,
                })
            except Exception as exc:
                records.append({
                    "relative_path": str(rel_path),
                    "error": str(exc),
                    "saved": False,
                })

    return pd.DataFrame(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="EMBCD DICOM De-identification & Deduplication Audit")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory of raw DICOM files")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for anonymized DICOMs")
    parser.add_argument("--report-csv", type=Path, required=True, help="Path to write CSV audit & SR report")
    parser.add_argument("--salt", type=str, default="EMBCD_JIMMA_IRB", help="Institutional salt for patient_id hashing")
    parser.add_argument("--keep-duplicates", action="store_true", help="Save duplicate pixel arrays instead of skipping")
    args = parser.parse_args()

    df = process_dicom_tree(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        salt=args.salt,
        skip_duplicates=not args.keep_duplicates,
    )
    args.report_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.report_csv, index=False)
    print(f"Processed {len(df)} DICOM files. Audit report saved to: {args.report_csv}")


if __name__ == "__main__":
    main()
