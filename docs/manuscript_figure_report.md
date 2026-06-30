# PHRC 5-seed guard figure report: ET transfer + dual guard

## Main result

- Baseline 5-seed ET transfer: accuracy 0.9632 ± 0.0163 SEM, specificity 0.9267 ± 0.0452 SEM.
- ET transfer + dual guard: accuracy 0.9700 ± 0.0139 SEM, specificity 1.0000 ± 0.0000 SEM, recall 0.9613 ± 0.0179 SEM.
- Public positive-only 5-seed majority ensemble recall: 1.0000; median delay 220.0 s; p95 delay 243.0 s.

## Files generated

- Fig1_target_performance.[png/tiff/pdf/svg]
- Fig2_error_delay_audit.[png/tiff/pdf/svg]
- Fig3_public_positive_majority.[png/tiff/pdf/svg]
- Fig4_method_schematic.[png/tiff/pdf/svg]
- target_performance_summary_regenerated.csv
- false_positive_files_regenerated.csv
- missed_fault_files_regenerated.csv
- long_delay_files_ge120s_regenerated.csv

## Reporting notes

- The method is a voltage-only feature-engineered transfer detector with ExtraTrees heads, not a deep-learning model.
- Figure error bars report SEM across the five accepted seeds; the CSV tables also retain SD for transparency.
- The 5-seed setting is a pre-declared repeated-split evaluation; public data are evaluated as an external positive-only set.
- Public specificity is not estimable because the current public set has no normal files.
- Detection delay remains tens to hundreds of seconds for some weak/public cases; do not compare this result with second-level multi-sensor short-circuit diagnosis papers.
- The late-horizon and single early-hit guards are fixed decision-layer rules, not post-hoc relabeling steps.
