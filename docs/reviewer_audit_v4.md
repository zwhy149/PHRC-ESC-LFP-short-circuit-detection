# Reviewer Audit v4

## Executive decision

- `SCI_v2_delay_scatter.png` is superseded. It should not be used as a manuscript main figure because the old delay computation produced quantized values from fixed confirmation windows.
- v4 reports online detection time from record start, not physical detection delay from a measured short-circuit trigger.
- SOTA comparison is now same-data/same-fold retraining across RF, SVM, CNN, LSTM, CNN-LSTM, Light-Transformer, and Proposed PHRC-ESC.
- The legacy fixed-threshold 0.1 ohm rescue is superseded. v4 uses a train-fold learned Normal-vs-0.1ohm hard-boundary calibrator.

## Key risks checked

- Exact-fold leakage snapshot: `{"source5Ah": {"exactDuplicateCurveGroups": [["data/5Ah/DT/1Ω19.xlsx", "data/5Ah/DT/1Ω20.xlsx"]], "foldChecks": [{"fold": 1, "exact_curve_signature_overlap": 0, "file_overlap": 0}, {"fold": 2, "exact_curve_signature_overlap": 0, "file_overlap": 0}, {"fold": 3, "exact_curve_signature_overlap": 0, "file_overlap": 0}, {"fold": 4, "exact_curve_signature_overlap": 0, "file_overlap": 0}, {"fold": 5, "exact_curve_signature_overlap": 0, "file_overlap": 0}]}, "target100Ah": {"exactDuplicateCurveGroups": [], "foldChecks": [{"fold": 1, "exact_curve_signature_overlap": 0, "file_overlap": 0}, {"fold": 2, "exact_curve_signature_overlap": 0, "file_overlap": 0}, {"fold": 3, "exact_curve_signature_overlap": 0, "file_overlap": 0}, {"fold": 4, "exact_curve_signature_overlap": 0, "file_overlap": 0}, {"fold": 5, "exact_curve_signature_overlap": 0, "file_overl`
- Near-duplicate cross-label pairs disclosed: 120
- Synthetic/augmented samples remain a limitation; v4 t-SNE marks them separately from real/raw samples.
- Target-transfer is supervised/few-shot transfer because target training folds are used. Do not claim unsupervised transfer.

## v4 headline metrics

- Proposed binary: accuracy 89.89%, macro-F1 81.46%, FPR 20.80%, FNR 20.80%.
- Proposed severity: accuracy 87.64%, macro-F1 87.75%, FPR 3.11%, FNR 12.00%.

## Ablation interpretation rule

- Only modules with `promoted_to_main=1` should be claimed as improving the primary method.
- M5 uncertainty rejection is deployment-only and must not be mixed into primary accuracy.

## Literature anchors

- Nature Communications 2025 model-constrained deep learning for online Li-ion fault diagnosis: https://www.nature.com/articles/s41467-025-56832-8
- Journal of Power Sources 2024 ViT transfer-learning battery fault diagnosis: https://doi.org/10.1016/j.jpowsour.2024.235610
- Scientific Reports 2025 voltage fault diagnosis review context for RF/SVM/CNN/LSTM/GNN baselines: https://www.nature.com/articles/s41598-025-13188-9

## v4 PNG outputs

- .\figures\SCI_v4_ablation_incremental.png
- .\figures\SCI_v4_detection_time_100Ah.png
- .\figures\SCI_v4_detection_time_5Ah.png
- .\figures\SCI_v4_sota_same_data.png
- .\figures\SCI_v4_tsne_100Ah.png
- .\figures\SCI_v4_tsne_5Ah.png