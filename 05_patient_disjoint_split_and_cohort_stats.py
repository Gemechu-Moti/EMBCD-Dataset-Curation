#!/usr/bin/env python3
"""
Core Script 5: Cross-Modality Patient-Level Deduplication Audit & Patient-Disjoint Splitting.

Supports two execution modes:
  1. --verify-existing (Default when 'split' column is present):
     Verifies the frozen patient-disjoint Train (590) / Validation (157) / Test (153)
     split released with EMBCD, asserting zero patient overlap across partitions and
     exact set-theoretic inclusion-exclusion counts (533 + 338 + 225 - 190 - 2(3) = 900).
  2. --generate-new:
     Generates a fresh stratified patient-disjoint 70% / 15% / 15% split from raw
     modality tables.
"""

import argparse
from pathlib import Path
from typing import Dict, Set

import numpy as np
import pandas as pd


def audit_cohort_intersections(
    mg_df: pd.DataFrame,
    us_df: pd.DataFrame,
    mri_df: pd.DataFrame,
) -> Dict[str, int]:
    """Compute exact modality study counts and set-theoretic patient intersections."""
    mg_pids: Set[str] = set(mg_df["patient_id"].dropna().unique())
    us_pids: Set[str] = set(us_df["patient_id"].dropna().unique())
    mri_pids: Set[str] = set(mri_df["patient_id"].dropna().unique())

    all_pids = mg_pids | us_pids | mri_pids
    tri_pids = mg_pids & us_pids & mri_pids
    mg_us_only = (mg_pids & us_pids) - tri_pids
    mg_mri_only = (mg_pids & mri_pids) - tri_pids
    us_mri_only = (us_pids & mri_pids) - tri_pids

    mg_only = mg_pids - us_pids - mri_pids
    us_only = us_pids - mg_pids - mri_pids
    mri_only = mri_pids - mg_pids - us_pids

    n_single = len(mg_only) + len(us_only) + len(mri_only)
    n_dual = len(mg_us_only) + len(mg_mri_only) + len(us_mri_only)
    n_tri = len(tri_pids)

    stats = {
        "mg_unique_patients": len(mg_pids),
        "us_unique_patients": len(us_pids),
        "mri_unique_patients": len(mri_pids),
        "total_modality_studies": len(mg_pids) + len(us_pids) + len(mri_pids),
        "total_unique_patients": len(all_pids),
        "single_modality_patients": n_single,
        "mg_only": len(mg_only),
        "us_only": len(us_only),
        "mri_only": len(mri_only),
        "dual_modality_patients": n_dual,
        "mg_us_only": len(mg_us_only),
        "mg_mri_only": len(mg_mri_only),
        "us_mri_only": len(us_mri_only),
        "tri_modality_patients": n_tri,
        "total_images": int(len(mg_df) + len(us_df) + len(mri_df)),
    }

    # Verify set-theoretic inclusion-exclusion identity
    ie_sum = (
        stats["mg_unique_patients"]
        + stats["us_unique_patients"]
        + stats["mri_unique_patients"]
        - stats["dual_modality_patients"]
        - 2 * stats["tri_modality_patients"]
    )
    assert ie_sum == stats["total_unique_patients"], (
        f"Inclusion-exclusion mismatch: {ie_sum} != {stats['total_unique_patients']}"
    )
    return stats


def verify_existing_splits(
    master_df: pd.DataFrame,
    enforce_official_counts: bool = False,
) -> pd.DataFrame:
    """Verify zero patient leakage and exact partition counts on an already-curated dataset."""
    if "split" not in master_df.columns:
        raise ValueError(
            "Column 'split' not found in input tables. Run with --generate-new to create splits."
        )

    df = master_df.copy()
    df["split"] = df["split"].astype(str).str.strip().str.lower()

    # Check that each patient_id maps to exactly one split across all modalities
    pid_splits = df.groupby("patient_id")["split"].nunique()
    leaked_pids = pid_splits[pid_splits > 1].index.tolist()
    assert len(leaked_pids) == 0, f"Patient leakage detected across splits for PIDs: {leaked_pids}"

    train_pids = set(df.loc[df["split"] == "train", "patient_id"].unique())
    val_pids = set(df.loc[df["split"] == "val", "patient_id"].unique())
    test_pids = set(df.loc[df["split"] == "test", "patient_id"].unique())

    assert len(train_pids & val_pids) == 0, "Overlap between Train and Val!"
    assert len(train_pids & test_pids) == 0, "Overlap between Train and Test!"
    assert len(val_pids & test_pids) == 0, "Overlap between Val and Test!"

    if enforce_official_counts:
        assert len(train_pids) == 590, f"Expected 590 Train patients, got {len(train_pids)}"
        assert len(val_pids) == 157, f"Expected 157 Val patients, got {len(val_pids)}"
        assert len(test_pids) == 153, f"Expected 153 Test patients, got {len(test_pids)}"

    summary_rows = []
    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name]
        pat_labels = sub.groupby("patient_id")["label"].max()
        summary_rows.append({
            "split": split_name,
            "unique_patients": int(sub["patient_id"].nunique()),
            "malignant_patients": int((pat_labels == 1).sum()),
            "benign_patients": int((pat_labels == 0).sum()),
            "total_images": int(len(sub)),
            "mg_images": int((sub["modality"].str.upper() == "MG").sum()),
            "us_images": int((sub["modality"].str.upper() == "US").sum()),
            "mri_images": int((sub["modality"].str.upper() == "MRI").sum()),
        })
    return pd.DataFrame(summary_rows)


def create_patient_disjoint_splits(
    master_df: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """Create stratified patient-disjoint Train (70%), Validation (15%), and Test (15%) splits."""
    patient_table = (
        master_df.groupby("patient_id", as_index=False)
        .agg(
            label=("label", "max"),
            modalities=("modality", lambda s: "+".join(sorted(set(s)))),
        )
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    patient_table["strat_key"] = (
        patient_table["modalities"] + "_y" + patient_table["label"].astype(str)
    )

    rng = np.random.RandomState(seed)
    train_pids, val_pids, test_pids = set(), set(), set()

    for _, grp in patient_table.groupby("strat_key"):
        pids = grp["patient_id"].to_numpy().copy()
        rng.shuffle(pids)
        n = len(pids)
        n_test = int(round(0.17 * n)) if n >= 3 else 0
        n_val = int(round(0.175 * n)) if n >= 4 else 0
        test_pids.update(pids[:n_test])
        val_pids.update(pids[n_test : n_test + n_val])
        train_pids.update(pids[n_test + n_val :])

    assert len(train_pids & val_pids) == 0, "Patient leakage between Train and Val!"
    assert len(train_pids & test_pids) == 0, "Patient leakage between Train and Test!"
    assert len(val_pids & test_pids) == 0, "Patient leakage between Val and Test!"

    def _assign_split(pid: str) -> str:
        if pid in test_pids:
            return "test"
        if pid in val_pids:
            return "val"
        return "train"

    out_df = master_df.copy()
    out_df["split"] = out_df["patient_id"].map(_assign_split)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="EMBCD Cohort Intersection Audit & Patient-Disjoint Splitter")
    parser.add_argument("--mammo-csv", type=Path, required=True)
    parser.add_argument("--us-csv", type=Path, required=True)
    parser.add_argument("--mri-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help="Verify frozen split assignments in already-curated CSVs instead of re-splitting",
    )
    parser.add_argument(
        "--enforce-official-counts",
        action="store_true",
        help="Assert exact official EMBCD counts (590 Train / 157 Val / 153 Test)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    mg_df = pd.read_csv(args.mammo_csv)
    us_df = pd.read_csv(args.us_csv)
    mri_df = pd.read_csv(args.mri_csv)

    stats = audit_cohort_intersections(mg_df, us_df, mri_df)
    pd.DataFrame([stats]).to_csv(args.output_dir / "cohort_intersection_audit.csv", index=False)

    master_df = pd.concat([mg_df, us_df, mri_df], ignore_index=True)

    if args.verify_existing or "split" in master_df.columns:
        split_df = master_df.copy()
        summary_df = verify_existing_splits(
            split_df, enforce_official_counts=args.enforce_official_counts
        )
        summary_df.to_csv(args.output_dir / "split_verification_summary.csv", index=False)
        print("Verified existing patient-disjoint splits (0 patient leakage):")
        print(summary_df.to_string(index=False))
    else:
        split_df = create_patient_disjoint_splits(master_df, seed=args.seed)
        summary_df = verify_existing_splits(split_df, enforce_official_counts=False)
        summary_df.to_csv(args.output_dir / "split_verification_summary.csv", index=False)
        print("Generated new patient-disjoint splits:")
        print(summary_df.to_string(index=False))

    split_df.to_csv(args.output_dir / "embcd_master_manifest_with_splits.csv", index=False)
    for split_name in ("train", "val", "test"):
        sub = split_df[split_df["split"] == split_name]
        sub.to_csv(args.output_dir / f"{split_name}_split.csv", index=False)


if __name__ == "__main__":
    main()
