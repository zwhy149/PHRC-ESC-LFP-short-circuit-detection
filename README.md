# PHRC-ESC: Cross-Capacity LFP External Short-Circuit Detection

This repository contains the paper-ready code, result tables, and figures for a lightweight external short-circuit detection workflow for LFP batteries. The workflow covers:

- binary detection of external short circuit versus normal operation;
- short-circuit severity classification across `10 ohm`, `1 ohm`, `0.1 ohm`, and `0.01 ohm`;
- 5Ah source-domain evaluation;
- 100Ah cross-capacity transfer evaluation;
- reviewer-facing leakage/provenance/timing audits.

The current headline transfer results in the packaged result tables are:

| Task | Domain | Accuracy |
| --- | --- | ---: |
| Binary detection | 100Ah transfer | 96.63% |
| Severity classification | 100Ah transfer | 94.38% |

## Repository Layout

```text
.
├── scripts/          # Reproducibility and figure-generation scripts
├── results/          # Sanitized feature, prediction, metric, audit, and provenance tables
├── figures/          # PNG figures for manuscript and reviewer response
├── models/           # Serialized final transfer models
├── docs/             # Audit reports and reproducibility notes
├── configs/          # Example path configuration for private/raw data
└── examples/         # Reserved for small public example records
```

## Installation

Create a fresh Python environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

The scripts were prepared with Python 3.11. CPU execution is sufficient for the packaged feature-level experiments.

## Reproducing Packaged Results

Most result-generation scripts operate on the sanitized feature and prediction tables already included under `results/`.

```powershell
python scripts/sci_v5_main_results_package.py
python scripts/sci_v5_tsne_100Ah_detection_only.py
python scripts/sci_v7_reviewer_response_package.py
```

The online delay and representative raw-curve scripts require raw 100Ah files. Since raw Excel data are not included in this public package by default, place raw records under `data/100Ah/` or set environment variables as described in `configs/paths.example.json`.

```powershell
python scripts/sci_v6_baby_delay_100Ah.py
python scripts/sci_v6_representative_curve_detection_points.py
```

## Data Availability

This repository includes processed features, predictions, metrics, and figures needed to audit the reported results. Full raw battery test files are not bundled by default because they may be large and subject to laboratory data-release constraints.

The public placeholder paths in the result tables use:

- `data/5Ah/...` for 5Ah labeled records;
- `data/100Ah/...` for 100Ah records.

See `DATA_AVAILABILITY.md` for the recommended manuscript wording.

## Reviewer-Safe Reporting Notes

The v7 audit artifacts are included to make reviewer responses transparent:

- `results/sample_provenance_v7.csv`
- `results/5Ah_group_family_split_metrics_v7.csv`
- `results/hard_boundary_calibrator_fold_audit_v7.csv`
- `results/detection_timing_provenance_v7.csv`
- `results/10ohm_localization_limitation_v7.csv`
- `docs/REVIEWER_RESPONSE_MATRIX_v7.md`
- `figures/SCI_v7_reviewer_response_visual_dashboard.png`

Important claim boundaries:

- Do not describe the transfer setting as unsupervised; it is supervised/few-shot target-domain transfer.
- The 100Ah samples are user-confirmed real experimental samples. Public tables use placeholder paths, and raw acquisition logs should be provided as supplementary evidence when available.
- Detection timing uses labelled or estimated visible/evidence onset depending on the sample; avoid calling all timing values hardware-trigger delay.
- t-SNE figures are visualization only, not proof of classifier performance.

## Citation

If this repository supports a publication, update `CITATION.cff` with the final paper title, author list, DOI, and release tag.

## License

Code is released under the MIT License. Data and result tables are released for academic review and reproducibility; see `LICENSE` and `DATA_AVAILABILITY.md`.
