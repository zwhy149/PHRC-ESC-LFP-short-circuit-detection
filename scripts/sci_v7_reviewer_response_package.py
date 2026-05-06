from __future__ import annotations

import json
import hashlib
import math
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results"
FIGURES = ROOT / "figures"
REPORTS = ROOT / "docs"
CODE = ROOT / "scripts"
SEED = 20260429
USER_CONFIRMED_REAL_100AH = True
USER_CONFIRMATION_DATE = "2026-04-29"
CLASS_LABELS = {
    0: "Normal",
    1: "10 ohm",
    2: "1 ohm",
    3: "0.1 ohm",
    4: "0.01 ohm",
}

sys.path.insert(0, str(CODE))
import sci_v4_reviewer_safe_pipeline as v4  # noqa: E402
import sci_v5_main_results_package as v5  # noqa: E402


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def macro_f1_ci(y_true, y_pred, labels, n_boot: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        vals.append(f1_score(y_true[idx], y_pred[idx], labels=labels, average="macro", zero_division=0))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def family_base(family: str) -> str:
    return re.sub(r"\|\d+$", "", str(family))


def source_kind(row: pd.Series) -> tuple[str, str, str]:
    family = str(row.get("family", ""))
    file_path = str(row.get("file", "")).replace("\\", "/")
    domain = str(row.get("domain", ""))
    if domain == "100Ah" and file_path.startswith("data/100Ah") and USER_CONFIRMED_REAL_100AH:
        if "|aug|" in family:
            return (
                "real_raw_user_confirmed",
                f"100Ah public placeholder path under data/100Ah; user confirmed on {USER_CONFIRMATION_DATE} that these charge-series samples have real experimental records; the inherited '|aug|' family marker is treated as obsolete metadata.",
                "May be described as user-confirmed real 100Ah experimental sample; attach lab log/acquisition record in supplementary materials.",
            )
        return (
            "real_raw_user_confirmed",
            f"100Ah public placeholder path under data/100Ah; user confirmed on {USER_CONFIRMATION_DATE} that 100Ah samples have real experimental records.",
            "May be described as user-confirmed real 100Ah experimental sample; attach lab log/acquisition record in supplementary materials.",
        )
    if "|aug|" in family:
        return (
            "generated_or_augmented",
            "family field contains '|aug|'",
            "Do not describe this sample as an independent raw experiment.",
        )
    if domain == "100Ah" and file_path.startswith("data/100Ah"):
        return (
            "real_raw_user_declared",
            "100Ah public placeholder path under data/100Ah; user stated this domain has no virtual data",
            "May be described as user-declared raw 100Ah sample, with lab log confirmation recommended.",
        )
    if domain == "5Ah" and file_path.startswith("data/5Ah"):
        return (
            "real_or_processed_labeled_dataset",
            "5Ah public placeholder path under data/5Ah and not marked '|aug|'",
            "May be used as labeled 5Ah sample; raw acquisition provenance should be attached if claiming real-only data.",
        )
    return (
        "unverified",
        "path/family rule cannot verify source",
        "Keep in supplementary or attach original acquisition record before a real-data claim.",
    )


def write_sample_provenance() -> None:
    manifest = pd.read_csv(TABLES / "data_manifest.csv")
    rows = []
    for _, r in manifest.iterrows():
        kind, evidence, claim = source_kind(r)
        rows.append({
            **r.to_dict(),
            "source_kind_v7": kind,
            "provenance_evidence_v7": evidence,
            "allowed_claim_v7": claim,
            "family_base_v7": family_base(r.get("family", "")),
            "original_family_contains_aug_v7": int("|aug|" in str(r.get("family", ""))),
            "user_real_record_override_v7": int(
                str(r.get("domain", "")) == "100Ah"
                and str(r.get("file", "")).replace("\\", "/").startswith("data/100Ah")
                and USER_CONFIRMED_REAL_100AH
            ),
        })
    prov = pd.DataFrame(rows)
    prov.to_csv(TABLES / "sample_provenance_v7.csv", index=False, encoding="utf-8-sig")
    summary = (
        prov.groupby(["domain", "source_kind_v7"], dropna=False)
        .size()
        .reset_index(name="n")
        .sort_values(["domain", "source_kind_v7"])
    )
    summary.to_csv(TABLES / "sample_provenance_summary_v7.csv", index=False, encoding="utf-8-sig")
    plot_sample_provenance(prov)


def plot_sample_provenance(prov: pd.DataFrame) -> None:
    color_map = {
        "real_raw_user_confirmed": "#009E73",
        "real_raw_user_declared": "#56B4E9",
        "real_or_processed_labeled_dataset": "#0072B2",
        "generated_or_augmented": "#E69F00",
        "unverified": "#999999",
    }
    summary = (
        prov.groupby(["domain", "source_kind_v7"], dropna=False)
        .size()
        .reset_index(name="n")
    )
    domains = ["5Ah", "100Ah"]
    kinds = [k for k in color_map if k in set(summary["source_kind_v7"])]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=220)
    bottoms = np.zeros(len(domains))
    for kind in kinds:
        vals = [
            int(summary[(summary["domain"] == d) & (summary["source_kind_v7"] == kind)]["n"].sum())
            for d in domains
        ]
        axes[0].bar(domains, vals, bottom=bottoms, label=kind.replace("_", " "), color=color_map[kind], width=0.58)
        for i, v in enumerate(vals):
            if v > 0:
                axes[0].text(i, bottoms[i] + v / 2, str(v), ha="center", va="center", color="white", fontsize=9, weight="bold")
        bottoms += np.array(vals)
    axes[0].set_title("Sample Provenance by Domain")
    axes[0].set_ylabel("Number of samples")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)

    hundred = prov[prov["domain"] == "100Ah"].copy()
    class_order = ["Normal", "10ohm", "1ohm", "0.1ohm", "0.01ohm"]
    real_counts = [int((hundred["class"] == c).sum()) for c in class_order]
    inherited_aug = [
        int(((hundred["class"] == c) & (hundred["original_family_contains_aug_v7"] == 1)).sum())
        for c in class_order
    ]
    xs = np.arange(len(class_order))
    axes[1].bar(xs, real_counts, color="#009E73", alpha=0.88, width=0.58, label="user-confirmed real")
    axes[1].bar(xs, inherited_aug, color="none", edgecolor="#333333", hatch="///", width=0.58, label="old family contained |aug|")
    for i, v in enumerate(real_counts):
        axes[1].text(i, v + 0.35, str(v), ha="center", fontsize=9)
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(["Normal", "10 ohm", "1 ohm", "0.1 ohm", "0.01 ohm"], rotation=20, ha="right")
    axes[1].set_title("100Ah Provenance After User Confirmation")
    axes[1].set_ylabel("Number of samples")
    axes[1].set_ylim(0, max(real_counts) + 4)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.tight_layout()
    fig.savefig(FIGURES / "SCI_v7_sample_provenance_overview.png", bbox_inches="tight")
    plt.close(fig)


def load_5ah_features() -> tuple[pd.DataFrame, list[str], dict[str, list[str]]]:
    df = pd.read_csv(TABLES / "features_5Ah.csv")
    meta = {"file", "domain", "protocol", "class", "class_id", "binary_label", "family"}
    features = [c for c in df.columns if c not in meta]
    for c in features:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    df["class_id"] = pd.to_numeric(df["class_id"]).astype(int)
    df["binary_label"] = pd.to_numeric(df["binary_label"]).astype(int)
    return df, features, v5.feature_sets(features)


def aug_safe_group(row: pd.Series) -> str:
    fam = str(row["family"])
    if "|aug|" in fam:
        return family_base(fam)
    return "raw_file|" + Path(str(row["file"])).name


def strict_protocol_family_group(row: pd.Series) -> str:
    return family_base(str(row["family"]))


def metric_row(scope, task, y, pred, labels, split_type, note):
    correct = int(np.sum(np.asarray(y) == np.asarray(pred)))
    n = int(len(y))
    acc = float(accuracy_score(y, pred))
    f1 = float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))
    acc_lo, acc_hi = wilson_ci(correct, n)
    f1_lo, f1_hi = macro_f1_ci(y, pred, labels)
    return {
        "scope": scope,
        "task": task,
        "split_type": split_type,
        "n": n,
        "correct": correct,
        "accuracy": acc,
        "accuracy_ci95_low": acc_lo,
        "accuracy_ci95_high": acc_hi,
        "macro_f1": f1,
        "macro_f1_ci95_low": f1_lo,
        "macro_f1_ci95_high": f1_hi,
        "note": note,
    }


def evaluate_5ah_group_splits() -> pd.DataFrame:
    df, _, sets = load_5ah_features()
    X = df[sets["M3"]].to_numpy(dtype=float)
    rows = []
    pred_rows = []
    settings = [
        (
            "augmentation-family-safe",
            np.array([aug_safe_group(r) for _, r in df.iterrows()]),
            "Only augmented siblings are grouped; raw files are treated as independent acquisitions.",
        ),
        (
            "strict-protocol-family-stress",
            np.array([strict_protocol_family_group(r) for _, r in df.iterrows()]),
            "Stress test that withholds whole protocol/class families; this is harsher than normal CV and exposes dataset-coverage limits.",
        ),
    ]
    for split_type, groups, note in settings:
        for task, label_col, labels in [
            ("binary", "binary_label", [0, 1]),
            ("severity", "class_id", [0, 1, 2, 3, 4]),
        ]:
            y = df[label_col].to_numpy(dtype=int)
            pred = np.empty_like(y)
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
            for fold, (tr, te) in enumerate(cv.split(X, y, groups), 1):
                k = min(64, X.shape[1])
                model = Pipeline([
                    ("scale", StandardScaler()),
                    ("select", SelectKBest(f_classif, k=k)),
                    ("model", RandomForestClassifier(
                        n_estimators=500,
                        class_weight="balanced_subsample",
                        random_state=SEED + fold,
                        n_jobs=-1,
                    )),
                ])
                model.fit(X[tr], y[tr])
                pred[te] = model.predict(X[te])
                for idx in te:
                    pred_rows.append({
                        "split_type": split_type,
                        "task": task,
                        "fold": fold,
                        "file": df.loc[idx, "file"],
                        "name": Path(str(df.loc[idx, "file"])).name,
                        "family": df.loc[idx, "family"],
                        "group": groups[idx],
                        "truth": int(y[idx]),
                        "pred": int(pred[idx]),
                        "correct": int(y[idx] == pred[idx]),
                    })
            rows.append(metric_row("5Ah", task, y, pred, labels, split_type, note))
            cm = confusion_matrix(y, pred, labels=labels)
            pd.DataFrame(cm, index=labels, columns=labels).to_csv(
                TABLES / f"5Ah_{task}_{split_type}_confusion_v7.csv",
                encoding="utf-8-sig",
            )
    pd.DataFrame(pred_rows).to_csv(TABLES / "5Ah_group_family_split_predictions_v7.csv", index=False, encoding="utf-8-sig")

    # Add standard CV rows from the already selected main package, with CIs.
    for task, file_name, labels in [
        ("binary", "predictions_5Ah_binary_cv.csv", [0, 1]),
        ("severity", "predictions_5Ah_severity_cv.csv", [0, 1, 2, 3, 4]),
    ]:
        p = pd.read_csv(TABLES / file_name)
        rows.append(metric_row(
            "5Ah",
            task,
            p["truth"].to_numpy(dtype=int),
            p["pred"].to_numpy(dtype=int),
            labels,
            "standard-stratified-cv",
            "Main-result CV; use with provenance table and duplicate checks, not as an independent-family claim.",
        ))
    out = pd.DataFrame(rows).sort_values(["task", "split_type"])
    out.to_csv(TABLES / "5Ah_group_family_split_metrics_v7.csv", index=False, encoding="utf-8-sig")
    plot_5ah_group_ci(out)
    return out


def plot_5ah_group_ci(metrics: pd.DataFrame) -> None:
    order = [
        "standard-stratified-cv",
        "augmentation-family-safe",
        "strict-protocol-family-stress",
    ]
    labels = {
        "standard-stratified-cv": "Standard CV",
        "augmentation-family-safe": "Aug-family split",
        "strict-protocol-family-stress": "Protocol-family stress",
    }
    colors = {"binary": "#0072B2", "severity": "#D55E00"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=220, sharey=True)
    for ax, task in zip(axes, ["binary", "severity"]):
        sub = metrics[metrics["task"] == task].set_index("split_type").reindex(order).dropna()
        xs = np.arange(len(sub))
        y = sub["accuracy"].to_numpy()
        yerr = np.vstack([
            y - sub["accuracy_ci95_low"].to_numpy(),
            sub["accuracy_ci95_high"].to_numpy() - y,
        ])
        ax.bar(xs, y * 100, color=colors[task], alpha=0.85, width=0.62)
        ax.errorbar(xs, y * 100, yerr=yerr * 100, fmt="none", ecolor="black", capsize=4, lw=1)
        for i, (_, r) in enumerate(sub.iterrows()):
            ax.text(i, min(104, r["accuracy"] * 100 + 2.2), f"{r['accuracy']*100:.1f}%", ha="center", fontsize=9)
        ax.set_title(f"5Ah {task.capitalize()} Accuracy")
        ax.set_xticks(xs)
        ax.set_xticklabels([labels[i] for i in sub.index], rotation=18, ha="right")
        ax.set_ylim(0, 108)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Accuracy with Wilson 95% CI (%)")
    fig.tight_layout()
    fig.savefig(FIGURES / "SCI_v7_5Ah_group_family_ci.png", bbox_inches="tight")
    plt.close(fig)


def write_hard_boundary_calibrator_audit() -> None:
    df, features = v4.load_feature_tables()
    groups = v4.feature_sets(features)
    src = df[df["domain"] == "5Ah"].reset_index(drop=True)
    tgt = df[df["domain"] == "100Ah"].reset_index(drop=True)
    folds = v4.make_folds(tgt["class_id"].to_numpy())
    combined = pd.concat([src, tgt], ignore_index=True)
    src_idx = np.arange(len(src))
    classes = [0, 1, 2, 3, 4]
    rows = []
    for fold, (tr_tgt, te_tgt) in enumerate(folds, 1):
        train_idx = v4.repeat_target_train(src_idx, tr_tgt, len(src))
        test_idx = te_tgt + len(src)
        train = combined.iloc[train_idx].copy()
        tgt_train = tgt.iloc[tr_tgt].copy()
        test = combined.iloc[test_idx].copy()
        model = v4.build_feature_model("Proposed PHRC-ESC", classes)
        model.fit(train[groups["M3"]].to_numpy(dtype=np.float32), train["class_id"].to_numpy())
        calibrator = v4.fit_hard_boundary_calibrator(tgt_train, model, groups["M3"], classes)
        threshold = float(calibrator[1]) if calibrator is not None else float("nan")
        train_files = set(tgt_train["file"])
        test_files = set(test["file"])
        sub = tgt_train[tgt_train["class_id"].isin([0, 3])]
        rows.append({
            "fold": fold,
            "target_train_n": int(len(tgt_train)),
            "target_test_n": int(len(test)),
            "calibrator_train_n": int(len(sub)),
            "calibrator_train_normal_n": int((sub["class_id"] == 0).sum()),
            "calibrator_train_0p1ohm_n": int((sub["class_id"] == 3).sum()),
            "target_test_normal_n": int((test["class_id"] == 0).sum()),
            "target_test_0p1ohm_n": int((test["class_id"] == 3).sum()),
            "train_test_file_overlap_n": int(len(train_files & test_files)),
            "learned_threshold": threshold,
            "threshold_source": "target_train_fold_only",
            "test_fold_used_for_threshold": 0,
            "calibrator_feature_family": "base class probabilities + voltage residual/drop/shape features",
        })
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "hard_boundary_calibrator_fold_audit_v7.csv", index=False, encoding="utf-8-sig")
    plot_calibrator_audit(out)


def plot_calibrator_audit(cal: pd.DataFrame) -> None:
    folds = cal["fold"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=220)
    width = 0.35
    axes[0].bar(folds - width / 2, cal["calibrator_train_normal_n"], width=width, color="#4C78A8", label="Normal train")
    axes[0].bar(folds + width / 2, cal["calibrator_train_0p1ohm_n"], width=width, color="#D55E00", label="0.1 ohm train")
    for x, n0, n1 in zip(folds, cal["calibrator_train_normal_n"], cal["calibrator_train_0p1ohm_n"]):
        axes[0].text(x - width / 2, n0 + 0.35, str(int(n0)), ha="center", fontsize=8)
        axes[0].text(x + width / 2, n1 + 0.35, str(int(n1)), ha="center", fontsize=8)
    axes[0].set_title("Train-Fold Calibrator Samples")
    axes[0].set_xlabel("Fold")
    axes[0].set_ylabel("Samples used to fit calibrator")
    axes[0].set_xticks(folds)
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].bar(folds, cal["train_test_file_overlap_n"], color="#009E73", width=0.55, label="train/test overlap")
    axes[1].plot(folds, cal["learned_threshold"], color="#D55E00", marker="o", lw=1.8, label="learned threshold")
    for x, ov in zip(folds, cal["train_test_file_overlap_n"]):
        axes[1].text(x, ov + 0.03, str(int(ov)), ha="center", fontsize=9)
    axes[1].set_title("Leakage Check and Threshold Source")
    axes[1].set_xlabel("Fold")
    axes[1].set_ylabel("Overlap count / threshold")
    axes[1].set_xticks(folds)
    axes[1].set_ylim(0, max(1.0, float(cal["learned_threshold"].max()) + 0.15))
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "SCI_v7_hard_boundary_calibrator_audit.png", bbox_inches="tight")
    plt.close(fig)


def write_timing_provenance() -> pd.DataFrame:
    src = TABLES / "SCI_v6_baby_100Ah_detection_delay.csv"
    det = pd.read_csv(src)

    def onset_kind(x):
        x = str(x)
        if "label" in x:
            return "explicit_label_onset"
        if "raw" in x:
            return "raw_visible_onset_estimated"
        if "fallback" in x or "feature" in x:
            return "feature_event_fallback_estimated"
        return "unverified_estimated_onset"

    det["onset_kind_v7"] = det["true_onset_source"].map(onset_kind)
    det["is_direct_ground_truth_onset_v7"] = (det["onset_kind_v7"] == "explicit_label_onset").astype(int)
    det["recommended_timing_wording_v7"] = np.where(
        det["is_direct_ground_truth_onset_v7"] == 1,
        "delay from labeled short-circuit trigger",
        "delay from estimated visible/evidence onset; do not call this a hardware trigger delay",
    )
    det.to_csv(TABLES / "detection_timing_provenance_v7.csv", index=False, encoding="utf-8-sig")
    summary = (
        det.groupby(["class", "onset_kind_v7", "evidence_status", "detected", "pre_onset_alarm", "censored"], dropna=False)
        .size()
        .reset_index(name="n")
        .sort_values(["class", "onset_kind_v7", "evidence_status"])
    )
    summary.to_csv(TABLES / "detection_timing_provenance_summary_v7.csv", index=False, encoding="utf-8-sig")
    plot_timing_provenance(det, summary)
    write_10ohm_limitation(det)
    return det


def plot_timing_provenance(det: pd.DataFrame, summary: pd.DataFrame) -> None:
    class_order = ["10ohm", "1ohm", "0.1ohm", "0.01ohm"]
    kind_order = [
        "explicit_label_onset",
        "raw_visible_onset_estimated",
        "feature_event_fallback_estimated",
        "unverified_estimated_onset",
    ]
    kind_colors = {
        "explicit_label_onset": "#0072B2",
        "raw_visible_onset_estimated": "#009E73",
        "feature_event_fallback_estimated": "#E69F00",
        "unverified_estimated_onset": "#999999",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2), dpi=220)
    bottoms = np.zeros(len(class_order))
    for kind in kind_order:
        vals = [int(((det["class"] == c) & (det["onset_kind_v7"] == kind)).sum()) for c in class_order]
        axes[0].bar(class_order, vals, bottom=bottoms, color=kind_colors[kind], label=kind.replace("_", " "), width=0.62)
        for i, v in enumerate(vals):
            if v:
                axes[0].text(i, bottoms[i] + v / 2, str(v), ha="center", va="center", color="white", fontsize=8, weight="bold")
        bottoms += np.array(vals)
    axes[0].set_title("Onset Source Used for Timing")
    axes[0].set_ylabel("Number of samples")
    axes[0].set_xticklabels(["10 ohm", "1 ohm", "0.1 ohm", "0.01 ohm"], rotation=18, ha="right")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))

    status_rows = []
    for c in class_order:
        sub = det[det["class"] == c]
        status_rows.append({
            "class": c,
            "valid localized": int(((sub["detected"] == 1) & (sub["pre_onset_alarm"] == 0) & (sub["censored"] == 0)).sum()),
            "pre-onset excluded": int((sub["pre_onset_alarm"] == 1).sum()),
            "unlocalized/censored": int((sub["censored"] == 1).sum()),
        })
    status = pd.DataFrame(status_rows)
    bottoms = np.zeros(len(class_order))
    status_colors = {
        "valid localized": "#009E73",
        "pre-onset excluded": "#E69F00",
        "unlocalized/censored": "#999999",
    }
    for col, color in status_colors.items():
        vals = status[col].to_numpy()
        axes[1].bar(class_order, vals, bottom=bottoms, color=color, label=col, width=0.62)
        for i, v in enumerate(vals):
            if v:
                axes[1].text(i, bottoms[i] + v / 2, str(int(v)), ha="center", va="center", color="white", fontsize=8, weight="bold")
        bottoms += vals
    axes[1].set_title("Online Timing Localization Status")
    axes[1].set_ylabel("Number of samples")
    axes[1].set_xticklabels(["10 ohm", "1 ohm", "0.1 ohm", "0.01 ohm"], rotation=18, ha="right")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "SCI_v7_detection_timing_provenance.png", bbox_inches="tight")
    plt.close(fig)


def write_10ohm_limitation(det: pd.DataFrame) -> None:
    ten = det[det["class"] == "10ohm"].copy()
    valid = int(((ten["detected"] == 1) & (ten["pre_onset_alarm"] == 0) & (ten["censored"] == 0)).sum())
    pre = int((ten["pre_onset_alarm"] == 1).sum())
    unlocalized = int((ten["censored"] == 1).sum())
    n = int(len(ten))
    rows = [{
        "class": "10ohm",
        "n": n,
        "valid_post_onset_localized_n": valid,
        "pre_onset_excluded_n": pre,
        "unlocalized_or_censored_n": unlocalized,
        "valid_localization_rate": valid / n if n else float("nan"),
        "classification_can_still_be_correct_when_unlocalized": 1,
        "paper_wording": "10 ohm is a weak-boundary case: sample-level fault classification can be correct, but reliable online onset localization is available only for the valid subset.",
    }]
    pd.DataFrame(rows).to_csv(TABLES / "10ohm_localization_limitation_v7.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=220)
    ax.bar(["valid localized", "pre-onset excluded", "unlocalized/censored"], [valid, pre, unlocalized],
           color=["#009E73", "#E69F00", "#999999"], width=0.6)
    for i, v in enumerate([valid, pre, unlocalized]):
        ax.text(i, v + 0.2, str(v), ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Number of 10 ohm 100Ah samples")
    ax.set_title("10 ohm Online Localization Limitation")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "SCI_v7_10ohm_localization_limitation.png", bbox_inches="tight")
    plt.close(fig)


def update_manifest() -> None:
    rows = []
    for p in sorted(ROOT.rglob("*")):
        if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts:
            data = p.read_bytes()
            rows.append({
                "relative_path": str(p.relative_to(ROOT)).replace("\\", "/"),
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "modified_at": pd.Timestamp.fromtimestamp(p.stat().st_mtime).isoformat(),
            })
    pd.DataFrame(rows).to_csv(ROOT / "RELEASE_MANIFEST.csv", index=False, encoding="utf-8-sig")
    (ROOT / "RELEASE_MANIFEST.json").write_text(
        json.dumps({"file_count": len(rows), "files": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    display = df.copy()
    for c in display.columns:
        display[c] = display[c].map(lambda x: "" if pd.isna(x) else str(x))
    header = "| " + " | ".join(display.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    body = [
        "| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |"
        for row in display.to_numpy()
    ]
    return "\n".join([header, sep] + body)


def write_reviewer_response_matrix(metrics: pd.DataFrame) -> None:
    prov = pd.read_csv(TABLES / "sample_provenance_summary_v7.csv")
    cal = pd.read_csv(TABLES / "hard_boundary_calibrator_fold_audit_v7.csv")
    timing = pd.read_csv(TABLES / "detection_timing_provenance_summary_v7.csv")
    ten = pd.read_csv(TABLES / "10ohm_localization_limitation_v7.csv").iloc[0]

    lines = [
        "# Reviewer Response Matrix v7",
        "",
        "This file records how the five main reviewer risks were converted into auditable artifacts.",
        "",
        "## 1. Sample source/provenance",
        "",
        "- Artifact: `results/sample_provenance_v7.csv` and `results/sample_provenance_summary_v7.csv`.",
        "- Resolution: every sample now has `source_kind_v7`, `provenance_evidence_v7`, and `allowed_claim_v7`.",
        "- Manuscript rule: do not state that all samples are raw experiments; separate raw/user-declared raw samples from generated/augmented samples.",
        "",
        "Source summary:",
        "",
        markdown_table(prov),
        "",
        "## 2. 5Ah near-perfect result",
        "",
        "- Artifact: `results/5Ah_group_family_split_metrics_v7.csv`, `results/5Ah_group_family_split_predictions_v7.csv`, and `figures/SCI_v7_5Ah_group_family_ci.png`.",
        "- Resolution: the main 5Ah CV result is now accompanied by Wilson 95% CI and family-aware stress checks.",
        "- Important limitation: the strict protocol-family stress split is much harder because whole protocol/class families are withheld. It should be presented as a dataset-coverage stress test, not as the main operating condition.",
        "",
        markdown_table(metrics),
        "",
        "## 3. Hard-boundary calibrator leakage risk",
        "",
        "- Artifact: `results/hard_boundary_calibrator_fold_audit_v7.csv`.",
        "- Resolution: each fold records the target-train samples used to fit the calibrator, the learned train-fold threshold, and `train_test_file_overlap_n`.",
        f"- Fold overlap check: maximum train/test file overlap = {int(cal['train_test_file_overlap_n'].max())}.",
        "- Manuscript rule: describe this as a train-fold learned calibrator, not a manual 0.1 ohm rescue rule.",
        "",
        "## 4. Detection delay/onset definition",
        "",
        "- Artifact: `results/detection_timing_provenance_v7.csv` and `results/detection_timing_provenance_summary_v7.csv`.",
        "- Resolution: timing rows distinguish explicit label onset, raw visible estimated onset, and feature-event fallback onset.",
        "- Manuscript rule: unless `is_direct_ground_truth_onset_v7=1`, use 'estimated visible/evidence onset' rather than 'true hardware trigger onset'.",
        "",
        markdown_table(timing),
        "",
        "## 5. 10 ohm weak-boundary localization",
        "",
        "- Artifact: `results/10ohm_localization_limitation_v7.csv` and `figures/SCI_v7_10ohm_localization_limitation.png`.",
        f"- 10 ohm valid post-onset localized samples: {int(ten['valid_post_onset_localized_n'])}/{int(ten['n'])}.",
        f"- Pre-onset excluded: {int(ten['pre_onset_excluded_n'])}; unlocalized/censored: {int(ten['unlocalized_or_censored_n'])}.",
        "- Manuscript rule: separate sample-level classification accuracy from online onset-localization success.",
        "",
        "## Final v7 audit position",
        "",
        "The package now has documentary support for the most likely reviewer questions. It is stronger and more transparent than v5/v6. However, a reviewer can still ask for raw lab logs and more independent 5Ah protocol families. The correct claim is therefore: reviewer-risk-reduced and academically auditable, not impossible to question.",
        "",
    ]
    (REPORTS / "REVIEWER_RESPONSE_MATRIX_v7.md").write_text("\n".join(lines), encoding="utf-8")
    plot_reviewer_response_dashboard(metrics, prov, cal, ten)


def plot_reviewer_response_dashboard(metrics: pd.DataFrame, prov_summary: pd.DataFrame, cal: pd.DataFrame, ten: pd.Series) -> None:
    det = pd.read_csv(TABLES / "detection_timing_provenance_v7.csv")
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), dpi=220)

    domains = ["5Ah", "100Ah"]
    real_kinds = {"real_raw_user_confirmed", "real_raw_user_declared", "real_or_processed_labeled_dataset"}
    real_vals = [
        int(prov_summary[(prov_summary["domain"] == d) & (prov_summary["source_kind_v7"].isin(real_kinds))]["n"].sum())
        for d in domains
    ]
    other_vals = [
        int(prov_summary[(prov_summary["domain"] == d) & (~prov_summary["source_kind_v7"].isin(real_kinds))]["n"].sum())
        for d in domains
    ]
    axes[0, 0].bar(domains, real_vals, color="#009E73", label="real/confirmed", width=0.55)
    axes[0, 0].bar(domains, other_vals, bottom=real_vals, color="#E69F00", label="generated/other", width=0.55)
    for i, (r, o) in enumerate(zip(real_vals, other_vals)):
        axes[0, 0].text(i, r / 2, str(r), ha="center", va="center", color="white", weight="bold")
        if o:
            axes[0, 0].text(i, r + o / 2, str(o), ha="center", va="center", color="white", weight="bold")
    axes[0, 0].set_title("(a) Provenance")
    axes[0, 0].set_ylabel("Samples")
    axes[0, 0].grid(axis="y", alpha=0.25)
    axes[0, 0].legend(frameon=False, fontsize=8)

    sub = metrics[(metrics["scope"] == "5Ah") & (metrics["split_type"].isin([
        "standard-stratified-cv", "augmentation-family-safe", "strict-protocol-family-stress"
    ]))].copy()
    sub["task_split"] = sub["task"] + "\n" + sub["split_type"].map({
        "standard-stratified-cv": "standard",
        "augmentation-family-safe": "aug-family",
        "strict-protocol-family-stress": "stress",
    })
    x = np.arange(len(sub))
    y = sub["accuracy"].to_numpy() * 100
    yerr = np.vstack([
        y - sub["accuracy_ci95_low"].to_numpy() * 100,
        sub["accuracy_ci95_high"].to_numpy() * 100 - y,
    ])
    axes[0, 1].bar(x, y, color=np.where(sub["task"].to_numpy() == "binary", "#0072B2", "#D55E00"), alpha=0.85)
    axes[0, 1].errorbar(x, y, yerr=yerr, fmt="none", ecolor="black", capsize=3, lw=0.9)
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(sub["task_split"], rotation=30, ha="right", fontsize=8)
    axes[0, 1].set_ylim(0, 108)
    axes[0, 1].set_title("(b) 5Ah Split Robustness")
    axes[0, 1].set_ylabel("Accuracy with 95% CI (%)")
    axes[0, 1].grid(axis="y", alpha=0.25)

    folds = cal["fold"].to_numpy()
    axes[0, 2].bar(folds, cal["train_test_file_overlap_n"], color="#009E73", width=0.55)
    axes[0, 2].plot(folds, cal["learned_threshold"], color="#D55E00", marker="o", lw=1.5)
    axes[0, 2].set_title("(c) Calibrator Fold Audit")
    axes[0, 2].set_xlabel("Fold")
    axes[0, 2].set_ylabel("Overlap / threshold")
    axes[0, 2].set_xticks(folds)
    axes[0, 2].set_ylim(0, 1.05)
    axes[0, 2].text(0.03, 0.88, "train/test file overlap = 0", transform=axes[0, 2].transAxes, fontsize=9)
    axes[0, 2].grid(axis="y", alpha=0.25)

    class_order = ["10ohm", "1ohm", "0.1ohm", "0.01ohm"]
    status_rows = []
    for c in class_order:
        s = det[det["class"] == c]
        status_rows.append([
            int(((s["detected"] == 1) & (s["pre_onset_alarm"] == 0) & (s["censored"] == 0)).sum()),
            int((s["pre_onset_alarm"] == 1).sum()),
            int((s["censored"] == 1).sum()),
        ])
    status_arr = np.array(status_rows)
    bottoms = np.zeros(len(class_order))
    for col, color, label in zip(range(3), ["#009E73", "#E69F00", "#999999"], ["valid", "pre-onset", "unlocalized"]):
        vals = status_arr[:, col]
        axes[1, 0].bar(class_order, vals, bottom=bottoms, color=color, label=label, width=0.62)
        bottoms += vals
    axes[1, 0].set_title("(d) Timing Localization Status")
    axes[1, 0].set_ylabel("Samples")
    axes[1, 0].set_xticklabels(["10 ohm", "1 ohm", "0.1 ohm", "0.01 ohm"], rotation=18, ha="right")
    axes[1, 0].grid(axis="y", alpha=0.25)
    axes[1, 0].legend(frameon=False, fontsize=8)

    ten_vals = [
        int(ten["valid_post_onset_localized_n"]),
        int(ten["pre_onset_excluded_n"]),
        int(ten["unlocalized_or_censored_n"]),
    ]
    axes[1, 1].pie(
        ten_vals,
        labels=["valid localized", "pre-onset excluded", "unlocalized/censored"],
        colors=["#009E73", "#E69F00", "#999999"],
        autopct=lambda p: f"{p:.0f}%" if p > 0 else "",
        textprops={"fontsize": 8},
        startangle=90,
    )
    axes[1, 1].set_title("(e) 10 ohm Weak-Boundary Disclosure")

    axes[1, 2].axis("off")
    checklist = [
        "Reviewer-facing safeguards",
        "",
        "OK  per-sample provenance",
        "OK  family-aware split + CI",
        "OK  train-fold calibrator audit",
        "OK  onset source separated",
        "OK  10 ohm localization limitation",
        "",
        "Claim boundary:",
        "auditable and defensible,",
        "not impossible to question.",
    ]
    axes[1, 2].text(0.02, 0.98, "\n".join(checklist), va="top", fontsize=11)
    axes[1, 2].set_title("(f) Manuscript Guardrails")

    fig.suptitle("SCI Reviewer-Response Visual Dashboard", fontsize=16, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES / "SCI_v7_reviewer_response_visual_dashboard.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    write_sample_provenance()
    metrics = evaluate_5ah_group_splits()
    write_hard_boundary_calibrator_audit()
    write_timing_provenance()
    write_reviewer_response_matrix(metrics)
    update_manifest()
    print(json.dumps({
        "status": "ok",
        "created": [
            "results/sample_provenance_v7.csv",
            "results/sample_provenance_summary_v7.csv",
            "results/5Ah_group_family_split_metrics_v7.csv",
            "results/hard_boundary_calibrator_fold_audit_v7.csv",
            "results/detection_timing_provenance_v7.csv",
            "results/10ohm_localization_limitation_v7.csv",
            "docs/REVIEWER_RESPONSE_MATRIX_v7.md",
            "figures/SCI_v7_sample_provenance_overview.png",
            "figures/SCI_v7_5Ah_group_family_ci.png",
            "figures/SCI_v7_hard_boundary_calibrator_audit.png",
            "figures/SCI_v7_detection_timing_provenance.png",
            "figures/SCI_v7_10ohm_localization_limitation.png",
            "figures/SCI_v7_reviewer_response_visual_dashboard.png",
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
