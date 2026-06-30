from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
DOC = ROOT / "docs"

BASE_PRED = RES / "baseline_transfer_predictions.csv"
LATE_PRED = RES / "late_guard_predictions.csv"
DUAL_PRED = RES / "target_5seed_predictions.csv"

COLORS = {
    "gray": "#9AA1A6",
    "blue": "#1F77B4",
    "teal": "#2AA6A1",
    "orange": "#E69F00",
    "red": "#D55E00",
    "dark": "#374151",
    "line": "#CBD5E1",
}


def setup() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    DOC.mkdir(parents=True, exist_ok=True)
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "font.size": 8,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_all(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "tiff", "pdf", "svg"):
        kwargs = {}
        if ext in {"png", "tiff"}:
            kwargs["dpi"] = 600
        if ext == "tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(FIG / f"{stem}.{ext}", bbox_inches="tight", **kwargs)


def panel(ax: plt.Axes, label: str) -> None:
    ax.text(
        0.025,
        0.955,
        label,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontweight="bold",
        fontsize=12,
        bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
        zorder=30,
    )


def metric_row(frame: pd.DataFrame) -> dict[str, float | int]:
    y = frame["y_true"].astype(int).to_numpy()
    p = frame["y_pred"].astype(int).to_numpy()
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    specificity = tn / (tn + fp) if tn + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan
    return {
        "accuracy": (tp + tn) / len(frame),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def seed_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seed, g in pred[pred["split"] == "test"].groupby("seed", sort=True):
        row = {"seed": int(seed)}
        row.update(metric_row(g))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(metrics: pd.DataFrame, label: str) -> dict[str, float | str]:
    n = max(int(metrics["seed"].nunique()), 1)
    row: dict[str, float | str] = {"model": label, "n_seeds": n}
    for col in ["accuracy", "precision", "recall", "specificity", "f1", "fp", "fn"]:
        row[f"{col}_mean"] = float(metrics[col].mean())
        row[f"{col}_sd"] = float(metrics[col].std(ddof=1))
        row[f"{col}_sem"] = float(metrics[col].std(ddof=1) / np.sqrt(n))
    return row


def wilson_ci(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return np.nan, np.nan
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_seed_ci(values: np.ndarray, n_boot: int = 20000, seed: int = 2026) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return np.nan, np.nan
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def load_model_predictions() -> dict[str, pd.DataFrame]:
    dual = pd.read_csv(DUAL_PRED)
    seeds = sorted(dual["seed"].astype(int).drop_duplicates().tolist())
    base_all = pd.read_csv(BASE_PRED)
    base = base_all[base_all["seed"].astype(int).isin(seeds)].copy()
    late_all = pd.read_csv(LATE_PRED)
    late = late_all[late_all["seed"].astype(int).isin(seeds)].copy()
    return {
        "ET transfer": base,
        "ET transfer + late guard": late,
        "ET transfer + dual guard": dual,
    }


def make_ablation_and_ci_tables(preds: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    ci_rows = []
    stress_rows = []
    for label, pred in preds.items():
        sm = seed_metrics(pred)
        metric_rows.append(summarize(sm, label))
        test = pred[pred["split"] == "test"].copy()
        pooled = metric_row(test)
        n_total = int(len(test))
        n_pos = int((test["y_true"].astype(int) == 1).sum())
        n_neg = int((test["y_true"].astype(int) == 0).sum())
        ci_specs = [
            ("accuracy", int(pooled["tp"] + pooled["tn"]), n_total),
            ("recall", int(pooled["tp"]), n_pos),
            ("specificity", int(pooled["tn"]), n_neg),
            ("precision", int(pooled["tp"]), int(pooled["tp"] + pooled["fp"])),
        ]
        for metric, success, n in ci_specs:
            lo, hi = wilson_ci(success, n)
            blo, bhi = bootstrap_seed_ci(sm[metric].to_numpy(dtype=float))
            ci_rows.append(
                {
                    "model": label,
                    "metric": metric,
                    "pooled_value": success / n if n else np.nan,
                    "wilson95_low": lo,
                    "wilson95_high": hi,
                    "seed_mean": float(sm[metric].mean()),
                    "seed_bootstrap95_low": blo,
                    "seed_bootstrap95_high": bhi,
                    "successes": success,
                    "n": n,
                    "note": "pooled held-out appearances; repeated-split appearances are not fully independent",
                }
            )
        hard = test[(test["y_true"].astype(int) == 0) & (test["hard_negative"].astype(int) == 1)].copy()
        hard_fp = int((hard["y_pred"].astype(int) == 1).sum())
        stress_rows.append(
            {
                "model": label,
                "normal_heldout_appearances": n_neg,
                "normal_fp": int(pooled["fp"]),
                "specificity_pooled": int(pooled["tn"]) / n_neg if n_neg else np.nan,
                "hard_negative_appearances": int(len(hard)),
                "hard_negative_fp": hard_fp,
                "hard_negative_fpr": hard_fp / len(hard) if len(hard) else np.nan,
                "fault_heldout_appearances": n_pos,
                "fault_fn": int(pooled["fn"]),
            }
        )
    ablation = pd.DataFrame(metric_rows)
    ci = pd.DataFrame(ci_rows)
    stress = pd.DataFrame(stress_rows)
    ablation.to_csv(RES / "ablation_summary_sd_sem.csv", index=False, encoding="utf-8-sig")
    ci.to_csv(RES / "statistical_confidence_intervals.csv", index=False, encoding="utf-8-sig")
    stress.to_csv(RES / "hard_negative_stress_test.csv", index=False, encoding="utf-8-sig")
    return ablation, ci, stress


def make_literature_table() -> pd.DataFrame:
    rows = [
        {
            "study": "Model-constrained deep learning for online fault diagnosis in Li-ion batteries over stochastic conditions",
            "venue_year": "Nature Communications, 2025",
            "task_scope": "Online multi-fault diagnosis on large real-vehicle data; includes model transfer to different pack types",
            "reported_evidence": "AUROC/TPR improvement under low-FPR operating ranges; large 515-vehicle dataset",
            "relevance_to_this_work": "Motivates transfer/generalization and low false-alarm operation",
            "key_difference": "Uses large real-vehicle multi-signal/cloud-scale data and deep model constraints; our method is small-sample pure-voltage cross-capacity transfer",
            "url": "https://www.nature.com/articles/s41467-025-56832-8",
        },
        {
            "study": "Rapid diagnosis and assessment of lithium-ion battery short circuit in three seconds across a wide range of short-circuit resistances",
            "venue_year": "Applied Energy, 2025",
            "task_scope": "Rapid short-circuit diagnosis and severity assessment across short-circuit resistances",
            "reported_evidence": "Reports 95.7% diagnosis accuracy and <3.9% resistance-estimation error",
            "relevance_to_this_work": "Sets a strong benchmark for accuracy and fast detection",
            "key_difference": "Designed for 3-s rapid diagnosis; our current voltage-only cross-capacity detector has longer delays and should not claim second-level detection",
            "url": "https://ideas.repec.org/a/eee/appene/v390y2025ics0306261925006026.html",
        },
        {
            "study": "Impact of external short circuit on lithium-ion batteries: a post-mortem case study",
            "venue_year": "Journal of Materials Chemistry A, 2025",
            "task_scope": "Mechanistic impact of external short circuit on commercial cells",
            "reported_evidence": "Post-mortem CT/XRD/SEM-EDS evidence of ESC-induced structural deformation and electrode cracking",
            "relevance_to_this_work": "Supports treating ESC as a physically meaningful abuse mode rather than a purely statistical label",
            "key_difference": "Mechanistic post-mortem study, not online voltage-only detection",
            "url": "https://pubs.rsc.org/en/content/articlelanding/2025/ta/d5ta00705d",
        },
        {
            "study": "Machine Learning in Lithium-Ion Battery: Applications, Challenges, and Future Trends",
            "venue_year": "SN Computer Science, 2024",
            "task_scope": "Review of ML applications and challenges in lithium-ion battery research",
            "reported_evidence": "Highlights data availability, generalization, black-box issues, and small datasets; discusses transfer learning/few-shot learning trends",
            "relevance_to_this_work": "Motivates small-sample transfer learning and transparent feature/decision design",
            "key_difference": "Review paper; not a direct ESC detection benchmark",
            "url": "https://discovery.dundee.ac.uk/ws/portalfiles/portal/134452786/s42979-024-03046-2.pdf",
        },
        {
            "study": "Comparison among Machine Learning Models Applied in Lithium-ion Battery Internal Short Circuit Detection",
            "venue_year": "PHM Society European Conference, 2024",
            "task_scope": "Comparison of RF and neural-network-based algorithms for short-circuit detection",
            "reported_evidence": "Reports >90% synthetic-data accuracy and about 90% laboratory validation accuracy",
            "relevance_to_this_work": "Supports inclusion of classical ML baselines and historical feature classification",
            "key_difference": "Internal short-circuit focus and synthetic-to-lab setting; our work targets external short-circuit cross-capacity transfer",
            "url": "https://papers.phmsociety.org/index.php/phme/article/view/3980",
        },
    ]
    table = pd.DataFrame(rows)
    table.to_csv(RES / "literature_positioning_table.csv", index=False, encoding="utf-8-sig")
    return table


def fig_ablation_ci_stress(ablation: pd.DataFrame, ci: pd.DataFrame, stress: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(7.8, 3.25))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 0.9], wspace=0.55)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    panel(ax0, "(a)")
    metrics = ["accuracy", "recall", "specificity"]
    labels = ["Accuracy", "Recall", "Specificity"]
    x = np.arange(len(metrics))
    width = 0.24
    colors = [COLORS["gray"], COLORS["teal"], COLORS["blue"]]
    short = ["ET", "+ late", "+ dual"]
    for i, (_, row) in enumerate(ablation.iterrows()):
        means = [float(row[f"{m}_mean"]) for m in metrics]
        sems = [float(row[f"{m}_sem"]) for m in metrics]
        ax0.bar(x + (i - 1) * width, means, width, yerr=sems, capsize=2, color=colors[i], edgecolor="white", label=short[i])
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, rotation=25, ha="right")
    ax0.set_ylim(0.84, 1.035)
    ax0.set_ylabel("Metric value")
    ax0.set_title("Ablation with SEM")
    ax0.legend(frameon=False, loc="lower left")
    ax0.tick_params(axis="both", which="both", direction="in", top=False, right=False)

    panel(ax1, "(b)")
    dual_ci = ci[(ci["model"] == "ET transfer + dual guard") & (ci["metric"].isin(["accuracy", "recall", "specificity"]))].copy()
    dual_ci["metric"] = pd.Categorical(dual_ci["metric"], ["accuracy", "recall", "specificity"], ordered=True)
    dual_ci = dual_ci.sort_values("metric")
    y = np.arange(len(dual_ci))
    ax1.hlines(y, dual_ci["wilson95_low"], dual_ci["wilson95_high"], color=COLORS["line"], lw=2.8)
    ax1.scatter(dual_ci["pooled_value"], y, color=COLORS["blue"], edgecolor="white", linewidth=0.4, s=34)
    ax1.set_yticks(y)
    ax1.set_yticklabels(["Accuracy", "Recall", "Specificity"])
    ax1.set_xlim(0.84, 1.01)
    ax1.set_xlabel("Pooled value with Wilson 95% CI")
    ax1.set_title("Dual-guard uncertainty")
    ax1.tick_params(axis="both", which="both", direction="in", top=False, right=False)

    panel(ax2, "(c)")
    y = np.arange(len(stress))
    ax2.barh(y - 0.15, stress["normal_fp"], height=0.28, color=COLORS["red"], edgecolor="white", label="Normal FP")
    ax2.barh(y + 0.15, stress["fault_fn"], height=0.28, color=COLORS["orange"], edgecolor="white", label="Fault FN")
    ax2.set_yticks(y)
    ax2.set_yticklabels(["ET", "+ late", "+ dual"])
    ax2.set_xlabel("Pooled count")
    ax2.set_title("Residual errors")
    ax2.legend(frameon=False, loc="lower right")
    ax2.tick_params(axis="both", which="both", direction="in", top=False, right=False)
    save_all(fig, "Fig5_ablation_ci_stress")
    plt.close(fig)


def write_method_motivation(ablation: pd.DataFrame, ci: pd.DataFrame, stress: pd.DataFrame, literature: pd.DataFrame) -> None:
    dual = ablation[ablation["model"] == "ET transfer + dual guard"].iloc[0]
    spec_ci = ci[(ci["model"] == "ET transfer + dual guard") & (ci["metric"] == "specificity")].iloc[0]
    pub = pd.read_csv(RES / "public_positive_majority_summary.csv").iloc[0]
    def markdown_table(df: pd.DataFrame) -> str:
        cols = list(df.columns)
        out = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, row in df.iterrows():
            vals = [str(row[c]).replace("\n", " ").replace("|", "/") for c in cols]
            out.append("| " + " | ".join(vals) + " |")
        return "\n".join(out)

    lines = [
        "# Method motivation and innovation notes",
        "",
        "## Manuscript Positioning",
        "",
        "The defensible positioning is a pure-voltage, small-sample cross-capacity transfer detector for LFP external-short-circuit diagnosis. The model starts from 5 Ah source data and is calibrated for 100 Ah target cells through capacity-invariant prefix-shape features, target hard-negative awareness, multi-horizon ExtraTrees heads, and two fixed decision guards.",
        "",
        "Do not position the method as a deep-learning model, a full BMS multi-sensor diagnosis system, or a second-level short-circuit detector.",
        "",
        "## Literature-grounded motivation",
        "",
        "- Recent high-impact online battery-fault work emphasizes stochastic operating conditions, model transfer, and low false-alarm operation, but often relies on large real-vehicle or multi-signal data rather than a small pure-voltage laboratory transfer setting.",
        "- Rapid short-circuit diagnosis studies demonstrate very fast diagnosis under short post-fault windows, setting an important benchmark, but the present voltage-only cross-capacity setting should be framed as reusable low-sensor detection rather than fastest detection.",
        "- ESC has clear physical consequences in post-mortem studies, supporting the need for ESC-specific diagnosis instead of treating all voltage drops as generic anomalies.",
        "- Battery machine-learning reviews identify small datasets, generalization, and black-box behavior as central challenges; this motivates transparent feature engineering, repeated-seed reporting, and explicit hard-negative stress tests.",
        "",
        "## Proposed innovation statement",
        "",
        "PHRC-TAGS is a hard-negative-aware pure-voltage transfer detector. Its novelty is not a new deep network; it is the integration of capacity-invariant prefix-shape voltage descriptors, source-to-target calibration, hard-negative normal stress handling, multi-horizon evidence accumulation, and two fixed decision guards that suppress voltage-drift and isolated early-window false alarms.",
        "",
        "## Final target-test result",
        "",
        f"- Dual-guard target-test accuracy: {float(dual['accuracy_mean']):.4f} ± {float(dual['accuracy_sd']):.4f} SD; SEM {float(dual['accuracy_sem']):.4f}.",
        f"- Dual-guard target-test specificity: {float(dual['specificity_mean']):.4f} ± {float(dual['specificity_sd']):.4f} SD; pooled Wilson 95% CI [{float(spec_ci['wilson95_low']):.4f}, {float(spec_ci['wilson95_high']):.4f}].",
        f"- Dual-guard target-test recall: {float(dual['recall_mean']):.4f} ± {float(dual['recall_sd']):.4f} SD.",
        f"- Public positive-only majority-ensemble recall: {float(pub['positive_recall']):.4f}; public specificity is not estimable from the current public set.",
        "",
        "## What to include as experiments",
        "",
        "- Ablation: ET transfer -> late-horizon guard -> dual guard.",
        "- Hard-negative stress test: report normal FP and hard-negative FPR separately.",
        "- Statistical uncertainty: report seed SD/SEM and Wilson 95% CI for pooled held-out appearances; state that repeated-split appearances are not fully independent.",
        "- Public data: report positive recall and delay only.",
        "- Literature comparison: report task/data/sensor differences, not a single leaderboard.",
        "",
        "## Evaluation-risk controls",
        "",
        "- Do not hide that dual guard trades a small recall drop for zero false positives in the five accepted splits.",
        "- Do not use public data to claim specificity.",
        "- Do not compare detection delay against 3-s/second-level methods as if the tasks are identical.",
        "- Use SEM only for figure error bars and clearly label it; use SD and confidence intervals in tables.",
        "",
        "## Literature table",
        "",
        markdown_table(literature),
    ]
    (DOC / "method_motivation_and_innovation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    setup()
    preds = load_model_predictions()
    ablation, ci, stress = make_ablation_and_ci_tables(preds)
    literature = make_literature_table()
    fig_ablation_ci_stress(ablation, ci, stress)
    write_method_motivation(ablation, ci, stress, literature)
    print(ablation.to_string(index=False))
    print(ci[ci["model"] == "ET transfer + dual guard"].to_string(index=False))
    print(f"outputs written to {RES}")


if __name__ == "__main__":
    main()
