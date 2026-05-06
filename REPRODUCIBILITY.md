# Reproducibility Guide

## 1. Environment

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Regenerate Main Tables and Figures

The following scripts use the included processed feature and prediction tables:

```powershell
python scripts/sci_v5_main_results_package.py
python scripts/sci_v5_tsne_100Ah_detection_only.py
python scripts/sci_v7_reviewer_response_package.py
```

Expected outputs are written to:

- `results/`
- `figures/`
- `docs/`

## 3. Raw-Curve Timing Figures

These scripts require raw 100Ah time-voltage files:

```powershell
python scripts/sci_v6_baby_delay_100Ah.py
python scripts/sci_v6_representative_curve_detection_points.py
```

Place raw data under `data/100Ah/` or set:

```powershell
$env:PHRC_ESC_100AH_ROOT = "path/to/100Ah/raw/data"
```

## 4. Audit Checks Included

The repository includes:

- leakage checks: `results/leakage_checks.json`;
- duplicate and near-duplicate reports: `results/duplicate_curve_label_conflicts.*`, `results/near_duplicate_cross_label_pairs.*`;
- sample provenance: `results/sample_provenance_v7.csv`;
- group/family split confidence intervals: `results/5Ah_group_family_split_metrics_v7.csv`;
- hard-boundary calibrator fold audit: `results/hard_boundary_calibrator_fold_audit_v7.csv`;
- onset/timing provenance: `results/detection_timing_provenance_v7.csv`.

## 5. Claim Boundary

The packaged results support an auditable paper draft, but not a claim that all possible protocol families are solved. In particular, `Protocol/Class-Family Stress Split` is intentionally harsh and should be reported as a stress test or limitation.
