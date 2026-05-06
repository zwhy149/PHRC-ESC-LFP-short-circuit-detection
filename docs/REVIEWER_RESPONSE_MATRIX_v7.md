# Reviewer Response Matrix v7

This file records how the five main reviewer risks were converted into auditable artifacts.

## 1. Sample source/provenance

- Artifact: `results/sample_provenance_v7.csv` and `results/sample_provenance_summary_v7.csv`.
- Resolution: every sample now has `source_kind_v7`, `provenance_evidence_v7`, and `allowed_claim_v7`.
- Manuscript rule: do not state that all samples are raw experiments; separate raw/user-declared raw samples from generated/augmented samples.

Source summary:

| domain | source_kind_v7 | n |
| --- | --- | --- |
| 100Ah | real_raw_user_confirmed | 89 |
| 5Ah | generated_or_augmented | 40 |
| 5Ah | real_or_processed_labeled_dataset | 103 |

## 2. 5Ah near-perfect result

- Artifact: `results/5Ah_group_family_split_metrics_v7.csv`, `results/5Ah_group_family_split_predictions_v7.csv`, and `figures/SCI_v7_5Ah_group_family_ci.png`.
- Resolution: the main 5Ah CV result is now accompanied by Wilson 95% CI and family-aware stress checks.
- Important limitation: the strict protocol-family stress split is much harder because whole protocol/class families are withheld. It should be presented as a dataset-coverage stress test, not as the main operating condition.

| scope | task | split_type | n | correct | accuracy | accuracy_ci95_low | accuracy_ci95_high | macro_f1 | macro_f1_ci95_low | macro_f1_ci95_high | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5Ah | binary | augmentation-family-safe | 143 | 139 | 0.972027972027972 | 0.9302882153718061 | 0.9890697867202441 | 0.9515254237288135 | 0.8998599439775911 | 0.9895810564663023 | Only augmented siblings are grouped; raw files are treated as independent acquisitions. |
| 5Ah | binary | standard-stratified-cv | 143 | 143 | 1.0 | 0.9738384762900976 | 1.0 | 1.0 | 1.0 | 1.0 | Main-result CV; use with provenance table and duplicate checks, not as an independent-family claim. |
| 5Ah | binary | strict-protocol-family-stress | 143 | 86 | 0.6013986013986014 | 0.5195092918707351 | 0.6779824270971866 | 0.3913984917494214 | 0.3470319634703196 | 0.44587961766985273 | Stress test that withholds whole protocol/class families; this is harsher than normal CV and exposes dataset-coverage limits. |
| 5Ah | severity | augmentation-family-safe | 143 | 122 | 0.8531468531468531 | 0.7859160697795311 | 0.9018999169708175 | 0.8352671549100121 | 0.762278510170153 | 0.8977608041343962 | Only augmented siblings are grouped; raw files are treated as independent acquisitions. |
| 5Ah | severity | standard-stratified-cv | 143 | 142 | 0.993006993006993 | 0.9614538318329731 | 0.998764525907613 | 0.9944539411206078 | 0.9803065389845049 | 1.0 | Main-result CV; use with provenance table and duplicate checks, not as an independent-family claim. |
| 5Ah | severity | strict-protocol-family-stress | 143 | 73 | 0.5104895104895105 | 0.4293598003611475 | 0.5910703774631204 | 0.5425390526581003 | 0.4550329516877995 | 0.6171770587805013 | Stress test that withholds whole protocol/class families; this is harsher than normal CV and exposes dataset-coverage limits. |

## 3. Hard-boundary calibrator leakage risk

- Artifact: `results/hard_boundary_calibrator_fold_audit_v7.csv`.
- Resolution: each fold records the target-train samples used to fit the calibrator, the learned train-fold threshold, and `train_test_file_overlap_n`.
- Fold overlap check: maximum train/test file overlap = 0.
- Manuscript rule: describe this as a train-fold learned calibrator, not a manual 0.1 ohm rescue rule.

## 4. Detection delay/onset definition

- Artifact: `results/detection_timing_provenance_v7.csv` and `results/detection_timing_provenance_summary_v7.csv`.
- Resolution: timing rows distinguish explicit label onset, raw visible estimated onset, and feature-event fallback onset.
- Manuscript rule: unless `is_direct_ground_truth_onset_v7=1`, use 'estimated visible/evidence onset' rather than 'true hardware trigger onset'.

| class | onset_kind_v7 | evidence_status | detected | pre_onset_alarm | censored | n |
| --- | --- | --- | --- | --- | --- | --- |
| 0.01ohm | raw_visible_onset_estimated | instant_raw_evidence | 1 | 0 | 0 | 14 |
| 0.1ohm | raw_visible_onset_estimated | instant_raw_evidence | 1 | 0 | 0 | 20 |
| 10ohm | explicit_label_onset | pre_onset_alarm_excluded | 1 | 1 | 0 | 2 |
| 10ohm | feature_event_fallback_estimated | unlocalized | 0 | 0 | 1 | 10 |
| 10ohm | raw_visible_onset_estimated | instant_raw_evidence | 1 | 0 | 0 | 8 |
| 1ohm | feature_event_fallback_estimated | cusum_confirmation | 1 | 0 | 0 | 1 |
| 1ohm | feature_event_fallback_estimated | unlocalized | 0 | 0 | 1 | 8 |
| 1ohm | raw_visible_onset_estimated | instant_raw_evidence | 0 | 0 | 1 | 1 |
| 1ohm | raw_visible_onset_estimated | instant_raw_evidence | 1 | 0 | 0 | 9 |

## 5. 10 ohm weak-boundary localization

- Artifact: `results/10ohm_localization_limitation_v7.csv` and `figures/SCI_v7_10ohm_localization_limitation.png`.
- 10 ohm valid post-onset localized samples: 8/20.
- Pre-onset excluded: 2; unlocalized/censored: 10.
- Manuscript rule: separate sample-level classification accuracy from online onset-localization success.

## Final v7 audit position

The package now has documentary support for the most likely reviewer questions. It is stronger and more transparent than v5/v6. However, a reviewer can still ask for raw lab logs and more independent 5Ah protocol families. The correct claim is therefore: reviewer-risk-reduced and academically auditable, not impossible to question.
