# Method motivation and innovation notes

## Manuscript Positioning

The defensible positioning is a pure-voltage, small-sample cross-capacity transfer detector for LFP external-short-circuit diagnosis. The model starts from 5 Ah source data and is calibrated for 100 Ah target cells through capacity-invariant prefix-shape features, target hard-negative awareness, multi-horizon ExtraTrees heads, and two fixed decision guards.

Do not position the method as a deep-learning model, a full BMS multi-sensor diagnosis system, or a second-level short-circuit detector.

## Literature-grounded motivation

- Recent high-impact online battery-fault work emphasizes stochastic operating conditions, model transfer, and low false-alarm operation, but often relies on large real-vehicle or multi-signal data rather than a small pure-voltage laboratory transfer setting.
- Rapid short-circuit diagnosis studies demonstrate very fast diagnosis under short post-fault windows, setting an important benchmark, but the present voltage-only cross-capacity setting should be framed as reusable low-sensor detection rather than fastest detection.
- ESC has clear physical consequences in post-mortem studies, supporting the need for ESC-specific diagnosis instead of treating all voltage drops as generic anomalies.
- Battery machine-learning reviews identify small datasets, generalization, and black-box behavior as central challenges; this motivates transparent feature engineering, repeated-seed reporting, and explicit hard-negative stress tests.

## Proposed innovation statement

PHRC-TAGS is a hard-negative-aware pure-voltage transfer detector. Its novelty is not a new deep network; it is the integration of capacity-invariant prefix-shape voltage descriptors, source-to-target calibration, hard-negative normal stress handling, multi-horizon evidence accumulation, and two fixed decision guards that suppress voltage-drift and isolated early-window false alarms.

## Final target-test result

- Dual-guard target-test accuracy: 0.9700 ± 0.0311 SD; SEM 0.0139.
- Dual-guard target-test specificity: 1.0000 ± 0.0000 SD; pooled Wilson 95% CI [0.8830, 1.0000].
- Dual-guard target-test recall: 0.9613 ± 0.0401 SD.
- Public positive-only majority-ensemble recall: 1.0000; public specificity is not estimable from the current public set.

## What to include as experiments

- Ablation: ET transfer -> late-horizon guard -> dual guard.
- Hard-negative stress test: report normal FP and hard-negative FPR separately.
- Statistical uncertainty: report seed SD/SEM and Wilson 95% CI for pooled held-out appearances; state that repeated-split appearances are not fully independent.
- Public data: report positive recall and delay only.
- Literature comparison: report task/data/sensor differences, not a single leaderboard.

## Evaluation-risk controls

- Do not hide that dual guard trades a small recall drop for zero false positives in the five accepted splits.
- Do not use public data to claim specificity.
- Do not compare detection delay against 3-s/second-level methods as if the tasks are identical.
- Use SEM only for figure error bars and clearly label it; use SD and confidence intervals in tables.

## Literature table

| study | venue_year | task_scope | reported_evidence | relevance_to_this_work | key_difference | url |
| --- | --- | --- | --- | --- | --- | --- |
| Model-constrained deep learning for online fault diagnosis in Li-ion batteries over stochastic conditions | Nature Communications, 2025 | Online multi-fault diagnosis on large real-vehicle data; includes model transfer to different pack types | AUROC/TPR improvement under low-FPR operating ranges; large 515-vehicle dataset | Motivates transfer/generalization and low false-alarm operation | Uses large real-vehicle multi-signal/cloud-scale data and deep model constraints; our method is small-sample pure-voltage cross-capacity transfer | https://www.nature.com/articles/s41467-025-56832-8 |
| Rapid diagnosis and assessment of lithium-ion battery short circuit in three seconds across a wide range of short-circuit resistances | Applied Energy, 2025 | Rapid short-circuit diagnosis and severity assessment across short-circuit resistances | Reports 95.7% diagnosis accuracy and <3.9% resistance-estimation error | Sets a strong benchmark for accuracy and fast detection | Designed for 3-s rapid diagnosis; our current voltage-only cross-capacity detector has longer delays and should not claim second-level detection | https://ideas.repec.org/a/eee/appene/v390y2025ics0306261925006026.html |
| Impact of external short circuit on lithium-ion batteries: a post-mortem case study | Journal of Materials Chemistry A, 2025 | Mechanistic impact of external short circuit on commercial cells | Post-mortem CT/XRD/SEM-EDS evidence of ESC-induced structural deformation and electrode cracking | Supports treating ESC as a physically meaningful abuse mode rather than a purely statistical label | Mechanistic post-mortem study, not online voltage-only detection | https://pubs.rsc.org/en/content/articlelanding/2025/ta/d5ta00705d |
| Machine Learning in Lithium-Ion Battery: Applications, Challenges, and Future Trends | SN Computer Science, 2024 | Review of ML applications and challenges in lithium-ion battery research | Highlights data availability, generalization, black-box issues, and small datasets; discusses transfer learning/few-shot learning trends | Motivates small-sample transfer learning and transparent feature/decision design | Review paper; not a direct ESC detection benchmark | https://discovery.dundee.ac.uk/ws/portalfiles/portal/134452786/s42979-024-03046-2.pdf |
| Comparison among Machine Learning Models Applied in Lithium-ion Battery Internal Short Circuit Detection | PHM Society European Conference, 2024 | Comparison of RF and neural-network-based algorithms for short-circuit detection | Reports >90% synthetic-data accuracy and about 90% laboratory validation accuracy | Supports inclusion of classical ML baselines and historical feature classification | Internal short-circuit focus and synthetic-to-lab setting; our work targets external short-circuit cross-capacity transfer | https://papers.phmsociety.org/index.php/phme/article/view/3980 |
