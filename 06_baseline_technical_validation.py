#!/usr/bin/env python3
"""
Core Script 6: Self-Contained Technical Validation Benchmark (Dataset Descriptor Table 9).

Enforces strict pre-diagnostic feature filtering (excluding post-diagnostic BI-RADS,
pathology, and biopsy fields) and evaluates standardized baseline classifiers on the
frozen patient-disjoint Test split (ROC-AUC, PR-AUC, and Brier Score) to verify
technical usability of the released dataset.
"""

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer


LEAKAGE_KEYWORDS = (
    "birads",
    "diagnosis",
    "cancer_type",
    "pathology",
    "biopsy",
    "tumor_size",
    "lesion_size",
    "lymph_node",
    "label",
    "split",
    "patient_id",
    "modality_pid",
    "file_name",
    "roi_",
)

ALLOWED_PRE_DIAGNOSTIC_NUMERIC = ["age"]
ALLOWED_PRE_DIAGNOSTIC_CATEGORICAL = [
    "sex",
    "menopause_status",
    "family_history",
    "personal_history_of_cancer",
    "density_category",
    "breast_composition",
    "background_parenchymal_enhancement",
]


def assert_no_leakage_columns(cols: List[str]) -> None:
    """Guardrail ensuring zero post-diagnostic proxy features enter baseline validation."""
    for c in cols:
        c_low = c.lower()
        for kw in LEAKAGE_KEYWORDS:
            assert kw not in c_low, f"Leakage column detected in baseline features: {c}"


def evaluate_modality_baseline(df: pd.DataFrame, modality_name: str) -> Dict[str, object]:
    """Train on patient-level Train split and evaluate on patient-disjoint Test split."""
    num_cols = [c for c in ALLOWED_PRE_DIAGNOSTIC_NUMERIC if c in df.columns]
    cat_cols = [c for c in ALLOWED_PRE_DIAGNOSTIC_CATEGORICAL if c in df.columns]
    feature_cols = num_cols + cat_cols
    assert_no_leakage_columns(feature_cols)

    # Aggregate to patient level (one record per unique patient_id within modality)
    agg_dict = {c: "first" for c in feature_cols}
    agg_dict["label"] = "max"
    agg_dict["split"] = "first"
    pat_df = df.groupby("patient_id", as_index=False).agg(agg_dict)

    train_df = pat_df[pat_df["split"] == "train"]
    test_df = pat_df[pat_df["split"] == "test"]

    assert len(set(train_df["patient_id"]) & set(test_df["patient_id"])) == 0

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="constant", fill_value="not_reported")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore")),
                ]),
                cat_cols,
            ),
        ]
    )

    clf = Pipeline([
        ("prep", preprocessor),
        ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])

    clf.fit(train_df[feature_cols], train_df["label"].astype(int))
    y_test = test_df["label"].astype(int).to_numpy()
    probs = clf.predict_proba(test_df[feature_cols])[:, 1]

    return {
        "cohort": modality_name,
        "train_patients": int(len(train_df)),
        "test_patients": int(len(test_df)),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_test, probs)), 4),
        "brier_score": round(float(brier_score_loss(y_test, probs)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EMBCD Reproducible Technical Validation Benchmark")
    parser.add_argument("--manifest-csv", type=Path, required=True, help="embcd_master_manifest_with_splits.csv")
    parser.add_argument("--output-csv", type=Path, required=True, help="Output CSV for Table 9 validation metrics")
    args = parser.parse_args()

    df = pd.read_csv(args.manifest_csv)
    results: List[Dict[str, object]] = []

    for mod in ("MG", "US", "MRI"):
        sub = df[df["modality"].str.upper() == mod]
        if not sub.empty:
            results.append(evaluate_modality_baseline(sub, f"{mod}_Clinical_Baseline"))

    results.append(evaluate_modality_baseline(df, "All_Cohort_Union_Baseline"))

    res_df = pd.DataFrame(results)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(args.output_csv, index=False)
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    main()
