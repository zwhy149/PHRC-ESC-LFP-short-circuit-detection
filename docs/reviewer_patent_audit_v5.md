# Reviewer and Patent Audit v5

## Main conclusion

- Main accuracy is preserved from the validated high-accuracy pipeline: 100Ah transfer binary 96.63%; 100Ah severity 94.38%.
- `SCI_v2_delay_scatter.png` remains superseded; v5 uses online detection time from record start, not physical trigger delay.
- SOTA comparison now retrains RF, Linear-SVM, RBF-SVM, 1D-CNN, LSTM, CNN-LSTM and Light-Transformer on the same target folds used by Proposed PHRC-ESC.
- The patentable point should be framed as a lightweight physics-residual and hard-boundary calibration framework for ESC detection under cross-capacity transfer, not as generic CNN/LSTM usage.

## Reviewer risk audit

- Cross-label near-duplicate pairs disclosed: 120. They should be discussed as hard-boundary samples.
- Synthetic/augmented rows are present and are marked separately in t-SNE.
- Target transfer is supervised/few-shot; do not call it unsupervised.
- Shapelet/wavelet modules are not claimed as main contributors unless their ablation improves. In v5, M2/M3 are supplementary while M4 restores the safety-critical 0.1Ω-vs-Normal boundary.

## Main metrics

- Proposed binary: accuracy 96.63%, macro-F1 94.42%, macro-FPR 4.49%, macro-FNR 4.49%.
- Proposed severity: accuracy 94.38%, macro-F1 94.79%, macro-FPR 1.44%, macro-FNR 5.36%.

## Manuscript and patent safeguards

- The headline comparison must be described as same-data/same-fold retraining on this dataset. Literature values are not plotted as direct competitors because their datasets, trigger definitions and sampling conditions are not comparable.
- The 0.1ohm boundary module must be described as train-fold calibration using hard Normal samples, not as post-hoc correction on the target test fold.
- The detection-time figures report online alarm time from record start. They should not be called fault-trigger delay unless a reliable external short-circuit trigger timestamp is added later.
- M2/M3 are kept as tested supplementary modules because they did not improve the primary fold metric. The main promoted path is M0 -> M1 -> M4.

## Literature anchors for model families

- Nature Communications 2025 model-constrained deep learning for online Li-ion fault diagnosis: https://www.nature.com/articles/s41467-025-56832-8
- Journal of Power Sources 2024 Vision Transformer transfer-learning battery fault diagnosis: https://doi.org/10.1016/j.jpowsour.2024.235610
- Hybrid CNN-LSTM-attention battery anomaly/fault diagnosis family used as a deep sequence baseline reference: https://www.mdpi.com/2313-0105/11/10/384

## Patentability note

- Potentially patentable: multi-scale voltage residual + cross-domain few-shot calibration + hard-negative Normal discrimination workflow for external short circuit detection.
- Not patentable by itself: using CNN/LSTM/Transformer baselines, t-SNE, confusion matrices, or standard SVM/RF classifiers.

## v5 PNG outputs

- .\figures\SCI_v5_ablation_incremental.png
- .\figures\SCI_v5_detection_time_100Ah.png
- .\figures\SCI_v5_detection_time_5Ah.png
- .\figures\SCI_v5_sota_same_data.png
- .\figures\SCI_v5_tsne_100Ah.png
- .\figures\SCI_v5_tsne_5Ah.png