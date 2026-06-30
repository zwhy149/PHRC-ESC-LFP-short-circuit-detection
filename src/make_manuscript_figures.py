from __future__ import annotations

from pathlib import Path
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parents[1]
GUARD_LABEL = os.environ.get("GUARD_LABEL", "ET transfer + dual guard")
GUARD_SHORT_LABEL = os.environ.get("GUARD_SHORT_LABEL", "Dual guard")
RES = ROOT / "results"
FIG = ROOT / "figures"
DOC = ROOT / "docs"

FINAL_PRED = RES / "target_5seed_predictions.csv"
BASE_PRED = RES / "baseline_transfer_predictions.csv"
LATE_PRED = RES / "late_guard_predictions.csv"
PUBLIC_PRED = RES / "public_positive_seed_predictions.csv"
PUBLIC_ENSEMBLE = RES / "public_positive_majority_predictions.csv"

HORIZONS = (50, 75, 100, 150, 250, 400)

COLORS = {
    "blue": "#1F77B4",
    "teal": "#2AA6A1",
    "orange": "#E69F00",
    "red": "#D55E00",
    "gray": "#9AA1A6",
    "dark": "#374151",
    "light": "#F3F6FA",
    "line": "#CBD5E1",
}


def setup() -> None:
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
            "axes.linewidth": 0.8,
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


def metric_row(frame: pd.DataFrame, pred_col: str = "y_pred", delay_col: str = "delay_s") -> dict[str, float | int]:
    y = frame["y_true"].astype(int).to_numpy()
    p = frame[pred_col].astype(int).to_numpy()
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    delay = frame.loc[(frame["y_true"].astype(int) == 1) & (frame[pred_col].astype(int) == 1), delay_col]
    delay = pd.to_numeric(delay, errors="coerce").dropna().to_numpy(dtype=float)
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
        "median_delay_s": float(np.median(delay)) if len(delay) else np.nan,
        "p95_delay_s": float(np.quantile(delay, 0.95)) if len(delay) else np.nan,
    }


def seed_metrics(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seed, g in pred[pred["split"] == "test"].groupby("seed", sort=True):
        row = {"seed": int(seed)}
        row.update(metric_row(g))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_seed_metrics(metrics: pd.DataFrame, label: str) -> dict[str, float | str]:
    row: dict[str, float | str] = {"model": label, "n_seeds": int(metrics["seed"].nunique())}
    n = max(int(metrics["seed"].nunique()), 1)
    for col in ["accuracy", "precision", "recall", "specificity", "f1", "fp", "fn", "median_delay_s", "p95_delay_s"]:
        row[f"{col}_mean"] = float(metrics[col].mean())
        row[f"{col}_std"] = float(metrics[col].std(ddof=1))
        row[f"{col}_sem"] = float(metrics[col].std(ddof=1) / np.sqrt(n))
    return row


def load_predictions() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    guard = pd.read_csv(FINAL_PRED)
    base_all = pd.read_csv(BASE_PRED)
    seeds = sorted(guard["seed"].drop_duplicates().astype(int).tolist())
    base = base_all[base_all["seed"].astype(int).isin(seeds)].copy()
    public = pd.read_csv(PUBLIC_PRED)
    public_ensemble = pd.read_csv(PUBLIC_ENSEMBLE)
    return guard, base, public, public_ensemble


def export_tables(guard: pd.DataFrame, base: pd.DataFrame, public_ensemble: pd.DataFrame) -> pd.DataFrame:
    guard_metrics = seed_metrics(guard)
    base_metrics = seed_metrics(base)
    rows = [summarize_seed_metrics(base_metrics, "ET transfer")]
    late_path = LATE_PRED
    if late_path.exists():
        late_metrics = seed_metrics(pd.read_csv(late_path))
        rows.append(summarize_seed_metrics(late_metrics, "ET transfer + late guard"))
    rows.append(summarize_seed_metrics(guard_metrics, GUARD_LABEL))
    summary = pd.DataFrame(rows)
    summary.to_csv(RES / "target_performance_summary_regenerated.csv", index=False, encoding="utf-8-sig")
    guard_metrics.to_csv(RES / "target_5seed_metrics_regenerated.csv", index=False, encoding="utf-8-sig")
    base_metrics.to_csv(RES / "baseline_transfer_seed_metrics_regenerated.csv", index=False, encoding="utf-8-sig")

    test = guard[guard["split"] == "test"].copy()
    fp = test[(test["y_true"].astype(int) == 0) & (test["y_pred"].astype(int) == 1)].copy()
    fn = test[(test["y_true"].astype(int) == 1) & (test["y_pred"].astype(int) == 0)].copy()
    long_delay = test[
        (test["y_true"].astype(int) == 1)
        & (test["y_pred"].astype(int) == 1)
        & (pd.to_numeric(test["delay_s"], errors="coerce") >= 120.0)
    ].copy()
    fp.to_csv(RES / "false_positive_files_regenerated.csv", index=False, encoding="utf-8-sig")
    fn.to_csv(RES / "missed_fault_files_regenerated.csv", index=False, encoding="utf-8-sig")
    long_delay.sort_values(["delay_s", "seed"], ascending=[False, True]).to_csv(
        RES / "long_delay_files_ge120s_regenerated.csv", index=False, encoding="utf-8-sig"
    )
    public_ensemble.to_csv(RES / "public_positive_majority_predictions_regenerated.csv", index=False, encoding="utf-8-sig")
    return summary


def fig_main_performance(guard: pd.DataFrame, base: pd.DataFrame, summary: pd.DataFrame) -> None:
    guard_m = seed_metrics(guard)
    base_m = seed_metrics(base)
    late_m = None
    late_path = LATE_PRED
    if late_path.exists():
        late_m = seed_metrics(pd.read_csv(late_path))
    metrics = ["accuracy", "recall", "specificity", "f1"]
    labels = ["Accuracy", "Recall", "Specificity", "F1"]
    fig = plt.figure(figsize=(7.5, 3.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 0.9], wspace=0.55)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    panel(ax0, "(a)")
    x = np.arange(len(metrics))
    models = summary["model"].tolist()
    colors = [COLORS["gray"], COLORS["teal"], COLORS["blue"]][: len(models)]
    legend_labels = {
        "ET transfer": "ET",
        "ET transfer + late guard": "+ late",
        GUARD_LABEL: "+ dual",
    }
    width = 0.24 if len(models) >= 3 else 0.34
    offsets = (np.arange(len(models)) - (len(models) - 1) / 2) * width
    for offset, model, color in zip(offsets, models, colors):
        row = summary[summary["model"] == model].iloc[0]
        means = [float(row[f"{m}_mean"]) for m in metrics]
        sems = [float(row[f"{m}_sem"]) for m in metrics]
        ax0.bar(
            x + offset,
            means,
            width,
            yerr=sems,
            capsize=2,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            label=legend_labels.get(model, model),
        )
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, rotation=25, ha="right")
    ax0.set_ylim(0.78, 1.04)
    ax0.set_ylabel("Metric value")
    ax0.set_title("5-seed 100 Ah target-test")
    ax0.text(0.98, 0.93, "error bars: SEM", transform=ax0.transAxes, ha="right", va="top", fontsize=7.0, color=COLORS["dark"])
    ax0.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.02, 0.02), ncol=1, handlelength=1.1)
    ax0.tick_params(axis="both", which="both", direction="in", top=False, right=False)

    panel(ax1, "(b)")
    for seed in guard_m["seed"]:
        ys = [float(base_m.loc[base_m["seed"] == seed, "specificity"].iloc[0])]
        if late_m is not None:
            ys.append(float(late_m.loc[late_m["seed"] == seed, "specificity"].iloc[0]))
        ys.append(float(guard_m.loc[guard_m["seed"] == seed, "specificity"].iloc[0]))
        xs = list(range(len(ys)))
        ax1.plot(xs, ys, color=COLORS["line"], lw=1.0, zorder=1)
        for xpos, yval, color in zip(xs, ys, colors):
            face = "white" if xpos == 0 else color
            ax1.scatter(xpos, yval, s=34, facecolor=face, edgecolor=color, linewidth=0.8, zorder=3)
    tick_labels = ["Baseline"]
    if late_m is not None:
        tick_labels.append("Late")
    tick_labels.append(GUARD_SHORT_LABEL.replace(" guard", ""))
    ax1.set_xticks(range(len(tick_labels)))
    ax1.set_xticklabels(tick_labels)
    ax1.set_ylim(0.74, 1.04)
    ax1.set_ylabel("Specificity")
    ax1.set_title("False-alarm suppression")
    ax1.tick_params(axis="both", which="both", direction="in", top=False, right=False)

    panel(ax2, "(c)")
    test = guard[guard["split"] == "test"].copy()
    cm = confusion_matrix(test["y_true"].astype(int), test["y_pred"].astype(int), labels=[0, 1])
    im = ax2.imshow(cm, cmap="Blues", vmin=0)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Normal", "ESC"])
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["Normal", "ESC"])
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("True")
    ax2.set_title("Aggregated held-out confusion")
    for i in range(2):
        for j in range(2):
            ax2.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=10, color="#111827")
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    save_all(fig, "Fig1_target_performance")
    plt.close(fig)


def fig_error_delay(guard: pd.DataFrame, base: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.8, 3.2), gridspec_kw={"width_ratios": [0.9, 0.9, 1.2]})
    test_guard = guard[guard["split"] == "test"].copy()
    test_base = base[base["split"] == "test"].copy()
    fp_base = test_base[(test_base["y_true"].astype(int) == 0) & (test_base["y_pred"].astype(int) == 1)]
    fp_guard = test_guard[(test_guard["y_true"].astype(int) == 0) & (test_guard["y_pred"].astype(int) == 1)]
    files = sorted(set(fp_base["file_name"]).union(set(fp_guard["file_name"])))
    guard_col = GUARD_SHORT_LABEL
    counts = pd.DataFrame(
        {
            "file_name": files,
            "Baseline": [int((fp_base["file_name"] == f).sum()) for f in files],
            guard_col: [int((fp_guard["file_name"] == f).sum()) for f in files],
        }
    )
    y = np.arange(len(counts))
    panel(axes[0], "(a)")
    axes[0].barh(y - 0.16, counts["Baseline"], height=0.30, color=COLORS["gray"], edgecolor="white", label="Baseline")
    axes[0].barh(y + 0.16, counts[guard_col], height=0.30, color=COLORS["red"], edgecolor="white", label=GUARD_SHORT_LABEL)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(counts["file_name"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("FP count")
    axes[0].set_title("Normal false-alarm files")
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].tick_params(axis="both", which="both", direction="in", top=False, right=False)

    fn_guard = test_guard[(test_guard["y_true"].astype(int) == 1) & (test_guard["y_pred"].astype(int) == 0)]
    fn_counts = fn_guard["file_name"].value_counts()
    panel(axes[1], "(b)")
    if len(fn_counts):
        axes[1].barh(np.arange(len(fn_counts)), fn_counts.values, color=COLORS["orange"], edgecolor="white")
        axes[1].set_yticks(np.arange(len(fn_counts)))
        axes[1].set_yticklabels(fn_counts.index)
        axes[1].invert_yaxis()
    axes[1].set_xlabel("Miss count")
    axes[1].set_title("Remaining missed ESC files")
    axes[1].tick_params(axis="both", which="both", direction="in", top=False, right=False)

    detected = test_guard[
        (test_guard["y_true"].astype(int) == 1)
        & (test_guard["y_pred"].astype(int) == 1)
        & pd.to_numeric(test_guard["delay_s"], errors="coerce").notna()
    ].copy()
    severity_order = ["ESC-0.01ohm", "ESC-0.1ohm", "ESC-1ohm", "ESC-10ohm"]
    severity_pos = {name: i for i, name in enumerate(severity_order)}
    panel(axes[2], "(c)")
    rng = np.random.default_rng(7)
    for sev, group in detected.groupby("severity_name"):
        x = severity_pos.get(str(sev), len(severity_pos))
        jitter = rng.normal(0, 0.045, size=len(group))
        axes[2].scatter(
            np.full(len(group), x) + jitter,
            group["delay_s"].astype(float),
            s=18,
            color=COLORS["blue"] if "10ohm" not in str(sev) else COLORS["teal"],
            alpha=0.78,
            edgecolor="white",
            linewidth=0.35,
        )
    axes[2].set_xticks(np.arange(len(severity_order)))
    axes[2].set_xticklabels(["0.01 ohm", "0.1 ohm", "1 ohm", "10 ohm"], rotation=20, ha="right")
    axes[2].set_ylabel("Detection delay (s)")
    axes[2].set_title("Delay distribution by ESC severity")
    axes[2].tick_params(axis="both", which="both", direction="in", top=False, right=False)
    save_all(fig, "Fig2_error_delay_audit")
    plt.close(fig)


def fig_public_ensemble(public: pd.DataFrame, public_ensemble: pd.DataFrame) -> None:
    id_map = (
        public_ensemble[["file_name"]]
        .drop_duplicates()
        .sort_values("file_name")
        .reset_index(drop=True)
    )
    id_map["public_id"] = [f"P{i+1}" for i in range(len(id_map))]
    id_lookup = dict(zip(id_map["file_name"], id_map["public_id"]))
    id_map.to_csv(RES / "public_file_id_map_regenerated.csv", index=False, encoding="utf-8-sig")

    fig = plt.figure(figsize=(7.8, 3.35))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.85, 1.05], wspace=0.55)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    pivot = public.pivot_table(index="file_name", columns="seed", values="y_pred", aggfunc="first").sort_index()
    short_names = [id_lookup.get(str(x), str(x)[:8]) for x in pivot.index]
    panel(ax0, "(a)")
    im = ax0.imshow(pivot.to_numpy(dtype=float), cmap=mpl.colors.ListedColormap(["#F3F6FA", COLORS["blue"]]), vmin=0, vmax=1, aspect="auto")
    ax0.set_xticks(np.arange(len(pivot.columns)))
    ax0.set_xticklabels([str(c) for c in pivot.columns])
    ax0.set_yticks(np.arange(len(short_names)))
    ax0.set_yticklabels(short_names)
    ax0.set_xlabel("Seed model")
    ax0.set_title("Public positive predictions")
    ax0.tick_params(axis="both", which="both", direction="in", top=False, right=False)

    panel(ax1, "(b)")
    ordered = public_ensemble.sort_values(["vote_fraction", "file_name"])
    y = np.arange(len(ordered))
    ax1.barh(y, ordered["vote_fraction"], color=COLORS["teal"], edgecolor="white")
    ax1.set_yticks(y)
    ax1.set_yticklabels([id_lookup.get(str(x), "") for x in ordered["file_name"]])
    ax1.set_xlim(0, 1.05)
    ax1.set_xlabel("Positive vote fraction")
    ax1.set_title("5-seed majority evidence")
    ax1.tick_params(axis="both", which="both", direction="in", top=False, right=False)

    panel(ax2, "(c)")
    delay_order = public_ensemble.sort_values(["delay_s", "file_name"], ascending=[True, True])
    yy = np.arange(len(delay_order))
    ax2.hlines(yy, 0, delay_order["delay_s"].astype(float), color=COLORS["line"], lw=1.6)
    ax2.scatter(delay_order["delay_s"].astype(float), yy, color=COLORS["orange"], edgecolor="white", linewidth=0.4, s=28)
    ax2.set_yticks(yy)
    ax2.set_yticklabels([id_lookup.get(str(x), "") for x in delay_order["file_name"]])
    ax2.set_xlabel("Majority delay (s)")
    ax2.set_title("Public positive delay")
    ax2.tick_params(axis="both", which="both", direction="in", top=False, right=False)
    save_all(fig, "Fig3_public_positive_majority")
    plt.close(fig)


def fig_method_schematic() -> None:
    fig, ax = plt.subplots(figsize=(7.5, 2.55))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.0)
    ax.axis("off")
    panel(ax, "(a)")

    def box(x: float, y: float, w: float, h: float, text: str, fc: str, ec: str = "#CBD5E1") -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            facecolor=fc,
            edgecolor=ec,
            linewidth=0.8,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, color="#111827")

    def arrow(x0: float, y0: float, x1: float, y1: float) -> None:
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#64748B"))

    box(0.35, 1.75, 1.55, 0.62, "5 Ah source\nvoltage files", "#EAF3FB", COLORS["blue"])
    box(0.35, 0.72, 1.55, 0.62, "100 Ah target\ncalibration files", "#FDF4E3", COLORS["orange"])
    box(2.35, 1.22, 1.75, 0.72, "Capacity-invariant\nprefix-shape features", "#F8FAFC")
    box(4.55, 1.22, 1.65, 0.72, "ET heads\n50-400 s", "#EEF7F6", COLORS["teal"])
    box(6.65, 1.22, 1.55, 0.72, "Validation-selected\nthresholds", "#F8FAFC")
    box(8.55, 1.62, 1.15, 0.52, "ESC", "#FDECEA", COLORS["red"])
    box(8.55, 0.85, 1.15, 0.52, "Normal", "#F3F6FA", COLORS["gray"])
    box(5.15, 0.35, 1.25, 0.52, "single 50 s\nguard >=0.88", "#FFF8E8", COLORS["orange"])
    box(6.82, 0.35, 1.38, 0.52, "late-horizon\nguard +0.005", "#FFF8E8", COLORS["orange"])
    for xy in [(1.9, 2.06, 2.35, 1.62), (1.9, 1.03, 2.35, 1.52), (4.1, 1.58, 4.55, 1.58), (6.2, 1.58, 6.65, 1.58), (8.2, 1.58, 8.55, 1.88), (8.2, 1.58, 8.55, 1.11)]:
        arrow(*xy)
    arrow(7.43, 1.22, 7.43, 0.87)
    arrow(6.00, 1.22, 5.78, 0.87)
    ax.text(5.38, 2.25, "Pure-voltage cross-capacity transfer detector", ha="center", va="center", fontsize=10, fontweight="bold")
    ax.text(5.38, 0.12, "No current or temperature inputs; public data are positive-only, so specificity is not estimable there.", ha="center", va="bottom", fontsize=7.2, color=COLORS["dark"])
    save_all(fig, "Fig4_method_schematic")
    plt.close(fig)


def write_report(summary: pd.DataFrame, public_ensemble: pd.DataFrame) -> None:
    main = summary[summary["model"] == GUARD_LABEL].iloc[0]
    base = summary[summary["model"] == "ET transfer"].iloc[0]
    public_recall = float(public_ensemble["y_pred"].mean())
    delay = public_ensemble.loc[public_ensemble["y_pred"].astype(int) == 1, "delay_s"].astype(float).to_numpy()
    lines = [
        f"# PHRC 5-seed guard figure report: {GUARD_LABEL}",
        "",
        "## Main result",
        "",
        f"- Baseline 5-seed ET transfer: accuracy {float(base['accuracy_mean']):.4f} ± {float(base['accuracy_sem']):.4f} SEM, specificity {float(base['specificity_mean']):.4f} ± {float(base['specificity_sem']):.4f} SEM.",
        f"- {GUARD_LABEL}: accuracy {float(main['accuracy_mean']):.4f} ± {float(main['accuracy_sem']):.4f} SEM, specificity {float(main['specificity_mean']):.4f} ± {float(main['specificity_sem']):.4f} SEM, recall {float(main['recall_mean']):.4f} ± {float(main['recall_sem']):.4f} SEM.",
        f"- Public positive-only 5-seed majority ensemble recall: {public_recall:.4f}; median delay {float(np.median(delay)):.1f} s; p95 delay {float(np.quantile(delay, 0.95)):.1f} s.",
        "",
        "## Files generated",
        "",
        "- Fig1_target_performance.[png/tiff/pdf/svg]",
        "- Fig2_error_delay_audit.[png/tiff/pdf/svg]",
        "- Fig3_public_positive_majority.[png/tiff/pdf/svg]",
        "- Fig4_method_schematic.[png/tiff/pdf/svg]",
        "- target_performance_summary_regenerated.csv",
        "- false_positive_files_regenerated.csv",
        "- missed_fault_files_regenerated.csv",
        "- long_delay_files_ge120s_regenerated.csv",
        "",
        "## Reporting notes",
        "",
        "- The method is a voltage-only feature-engineered transfer detector with ExtraTrees heads, not a deep-learning model.",
        "- Figure error bars report SEM across the five accepted seeds; the CSV tables also retain SD for transparency.",
        "- The 5-seed setting is a pre-declared repeated-split evaluation; public data are evaluated as an external positive-only set.",
        "- Public specificity is not estimable because the current public set has no normal files.",
        "- Detection delay remains tens to hundreds of seconds for some weak/public cases; do not compare this result with second-level multi-sensor short-circuit diagnosis papers.",
        "- The late-horizon and single early-hit guards are fixed decision-layer rules, not post-hoc relabeling steps.",
    ]
    (DOC / "manuscript_figure_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    setup()
    guard, base, public, public_ensemble = load_predictions()
    summary = export_tables(guard, base, public_ensemble)
    fig_main_performance(guard, base, summary)
    fig_error_delay(guard, base)
    fig_public_ensemble(public, public_ensemble)
    fig_method_schematic()
    write_report(summary, public_ensemble)
    print(summary.to_string(index=False))
    print(f"figures written to {FIG}")


if __name__ == "__main__":
    main()
