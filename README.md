# EMBCD: Ethiopian Multimodal Breast Cancer Dataset — Curation & Validation Suite

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official data curation, privacy de-identification, 3D multiparametric MRI registration, dual-radiologist ROI quality-control, patient-disjoint splitting, and technical validation suite for the **Ethiopian Multimodal Breast Cancer Dataset (EMBCD)**.

## 1. Cohort & Identifier Architecture
* **Total Cohort:** **900 unique patients** across **1,096 modality-specific diagnostic studies** (**533** Digital Mammography [MG], **338** Breast Ultrasound [US], and **225** Multiparametric DCE-MRI [MRI]), comprising **38,363 standardized 16-bit PNG images** ($224 \times 224$ pixels).
* **Set-Theoretic Modality Intersection:**
  * **707 single-modality patients:** 342 MG-only, 147 US-only, 218 MRI-only
  * **190 dual-modality patients:** 186 MG + US, 2 MG + MRI, 2 US + MRI
  * **3 tri-modality patients:** MG + US + MRI
  * Exact identity: $533 + 338 + 225 - 190 - 2(3) = 900$ unique individuals.
* **Dual-Key Identifier Schema:**
  * `modality_pid`: Sequential modality-level study identifiers (`MG_PID001–533`, `US_PID001–338`, `MRI_PID001–225`; 1,096 total) mapped 1:1 to standardized image filenames.
  * `patient_id`: Master cross-modality anonymized patient hash (`900` unique individuals) linking examinations of the same patient across modality folders and enforcing zero-leakage patient-disjoint splits (**590 Train / 157 Validation / 153 Test**).

## 2. Repository Structure & 6 Core Standardized Scripts

```text
EMBCD-Dataset-Curation/
├── README.md                                       # Pipeline documentation & Zenodo DUA instructions
├── LICENSE                                         # MIT License
├── requirements.txt                                # Pinned Python dependencies
├── data_dictionary.csv                             # Machine-readable Table 2 schema & leakage tags
├── 01_dicom_audit_and_deid.py                      # Core 1 [Provenance]: DICOM tag scrubbing, UID regen, SHA-256 deduplication & SR parsing
├── 02_dicom_to_png_standardize.py                  # Core 2 [Provenance]: WindowCenter/Width extraction, aspect-preserving 224x224 16-bit PNGs
├── 03_mri_3d_euler_registration.py                 # Core 3 [Provenance + QC]: 3D Euler rigid registration onto T1CE & Mutual Information QC
├── 04_annotation_qc_and_irr.py                     # Core 4 [Provenance + QC]: CVAT XML parsing, SSIM ROI propagation, IRR (kappa/IoU) & alignment QC
├── 05_patient_disjoint_split_and_cohort_stats.py   # Core 5 [Executable QC]: Set-theoretic cohort audit & leak-free 590/157/153 split verification
└── 06_baseline_technical_validation.py             # Core 6 [Executable QC]: Reproducible baseline discrimination & calibration benchmark (Table 9)
```

## 3. Quickstart Installation

```bash
pip install -r requirements.txt
```

## 4. Verification Guide on the Released Curated Dataset (Reviewers & Users)

Because raw hospital DICOM files are withheld under Jimma University IRB privacy governance, Scripts `01` and `02` document the exact de-identification and 16-bit standardization pipeline, while Scripts `03`–`06` execute directly on the released curated dataset:

### Step 3 — Verify Post-Registration MRI Mutual Information
```bash
python 03_mri_3d_euler_registration.py \
  --mode verify-png-mi \
  --input-root /path/to/EMBCD/mri_images \
  --report-csv /path/to/audit/mri_registration_mi.csv
```

### Step 4 — Verify 1-to-1 Image–Label Alignment Across All 38,363 PNGs
```bash
python 04_annotation_qc_and_irr.py \
  --mode alignment-qc \
  --labels-csv /path/to/EMBCD/labels/mammo_labels.csv \
  --image-dir /path/to/EMBCD/mammo_images \
  --output-csv /path/to/audit/mammo_alignment_qc.csv
```

### Step 5 — Verify Cohort Deduplication (`900` Unique Patients) & Frozen Splits (`590 / 157 / 153`)
```bash
python 05_patient_disjoint_split_and_cohort_stats.py \
  --mammo-csv /path/to/EMBCD/labels/mammo_labels.csv \
  --us-csv /path/to/EMBCD/labels/us_labels.csv \
  --mri-csv /path/to/EMBCD/labels/mri_labels.csv \
  --verify-existing \
  --enforce-official-counts \
  --output-dir /path/to/audit/official_splits
```

### Step 6 — Reproduce Technical Validation Baseline Benchmark (Table 9)
```bash
python 06_baseline_technical_validation.py \
  --manifest-csv /path/to/audit/official_splits/embcd_master_manifest_with_splits.csv \
  --output-csv /path/to/audit/technical_validation_table9.csv
```

## 5. Data Access & Institutional Governance
* **Metadata, Split Manifests & Code:** Released openly under the **MIT License** / **CC-BY 4.0**.
* **De-Identified 16-Bit Image Archives (`MG`, `US`, `DCE-MRI`):** Hosted under **Restricted Access** on Zenodo in compliance with Jimma University Institutional Review Board (IRB) governance. Qualified researchers may request access via Zenodo by submitting a signed Data Use Agreement (DUA) for non-commercial academic research.
