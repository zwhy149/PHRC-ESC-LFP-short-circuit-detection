# PHRC-TAGS External Short-Circuit Transfer Detector

This repository contains the code, processed result tables, and manuscript figures for a pure-voltage cross-capacity external short-circuit detection study on LFP batteries.

The method uses 5 Ah source-domain voltage data as the base detector and transfers the detection protocol to 100 Ah target-domain cells. Public positive-only external short-circuit data are used as an external positive-recall check.

## Method Summary

PHRC-TAGS combines:

- capacity-invariant prefix-shape voltage features;
- multi-horizon ExtraTrees heads at 50, 75, 100, 150, 250, and 400 s;
- target-domain hard-negative calibration;
- a late-horizon voltage-drift guard for long-prefix false alarms;
- a single-early-hit guard for isolated 50 s alarms.

No current or temperature channels are used.

## Main Result

The final dual-guard operating point achieved the following 5-seed target-test performance on the 100 Ah held-out splits:

| Model | Accuracy mean ± SD | Specificity mean ± SD | Recall mean ± SD |
|---|---:|---:|---:|
| ET transfer | 0.9632 ± 0.0364 | 0.9267 ± 0.1011 | 0.9719 ± 0.0424 |
| ET transfer + late guard | 0.9709 ± 0.0399 | 0.9667 ± 0.0745 | 0.9719 ± 0.0424 |
| ET transfer + dual guard | 0.9700 ± 0.0311 | 1.0000 ± 0.0000 | 0.9613 ± 0.0401 |

For pooled held-out appearances, the final dual-guard operating point has:

- accuracy: 128/132 = 0.9697, Wilson 95% CI [0.9247, 0.9882];
- recall: 99/103 = 0.9612, Wilson 95% CI [0.9044, 0.9848];
- specificity: 29/29 = 1.0000, Wilson 95% CI [0.8830, 1.0000].

The public external dataset in this package is positive-only. Therefore, public specificity is not estimable. A 5-seed majority ensemble reached 11/11 positive recall on the public set, with median delay 220 s.

## Repository Layout

```text
src/
  run_transfer_experiment.py      Main cross-capacity training/evaluation entry point
  make_manuscript_figures.py      Figure generation script
  make_statistical_analysis.py    Ablation, confidence interval, stress-test analysis
  legacy/                         Feature and repeated-seed helper modules
results/                          Processed result tables used in the manuscript
figures/                          Exported PNG/TIFF/PDF/SVG manuscript figures
docs/                             Method motivation and positioning notes
```

## Reproduction

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure local raw-data paths with environment variables. See `config/paths.example.env` for the final operating-point settings.

- 5 Ah source data directory;
- 100 Ah target data directory;
- public positive-only dataset directory.

Run the final 5-seed dual-guard protocol:

```bash
set SOURCE_5AH_DIR=data/source_5Ah
set TARGET_100AH_DIR=data/target_100Ah
set PUBLIC_DATA_DIR=data/public
set N_SEEDS=5
set REGIME_SET=et_only
set LATE_HORIZON_MARGIN=0.005
set LATE_HORIZON_START_S=250
set EARLY_SINGLE_HIT_FLOOR=0.88
set EARLY_SINGLE_HIT_HORIZON_S=50
set OUT_SUBDIR=phrc_5seed_dual_guard_2026
python src/run_transfer_experiment.py
```

Generate figures and statistical tables:

```bash
set GUARD_LABEL=ET transfer + dual guard
set GUARD_SHORT_LABEL=Dual guard
python src/make_manuscript_figures.py
python src/make_statistical_analysis.py
```

## Reporting Notes

- Figure error bars use SEM across the five accepted seeds.
- CSV result tables retain both SD and SEM.
- Wilson intervals are reported for pooled held-out appearances; repeated split appearances are not fully independent.
- Public data are positive-only and should be reported only as positive recall and delay.
- The method is a classical voltage-feature transfer detector, not a deep-learning model.
