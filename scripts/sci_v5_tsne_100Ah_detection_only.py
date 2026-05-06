from pathlib import Path
import importlib.util

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "scripts"
TABLES = ROOT / "results"
FIGURES = ROOT / "figures"
SEED = 20260428

CLASS_LABELS = ["Normal", "10 Ω", "1 Ω", "0.1 Ω", "0.01 Ω"]
COLORS = ["#4C78A8", "#009E73", "#F2B701", "#D55E00", "#CC79A7"]

spec = importlib.util.spec_from_file_location("v5", CODE / "sci_v5_main_results_package.py")
v5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v5)


def main():
    _, target, features = v5.load_data()
    groups = v5.feature_sets(features)
    pred = pd.read_csv(TABLES / "predictions_100Ah_transfer_severity_cv.csv")
    keep = ["file", "truth", "pred", "correct", "confidence", "fold"]
    df = target.merge(pred[keep], on="file", how="left", validate="one_to_one")
    df["source_type"] = "User-confirmed real/raw 100Ah"
    df["correct"] = pd.to_numeric(df["correct"], errors="coerce").fillna(0).astype(int)
    df["truth"] = pd.to_numeric(df["truth"], errors="coerce").fillna(df["class_id"]).astype(int)
    df["pred"] = pd.to_numeric(df["pred"], errors="coerce").fillna(-1).astype(int)
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(0.0)

    X = StandardScaler().fit_transform(df[groups["M3"]].to_numpy(np.float32))
    emb = TSNE(
        n_components=2,
        perplexity=min(18, max(5, len(df) // 5)),
        init="pca",
        learning_rate="auto",
        random_state=SEED,
    ).fit_transform(X)
    df["tsne1"], df["tsne2"] = emb[:, 0], emb[:, 1]
    df[[
        "file", "name", "class", "class_id", "truth", "pred", "correct", "confidence",
        "fold", "source_type", "tsne1", "tsne2",
    ]].to_csv(TABLES / "SCI_v5_tsne_100Ah_detection_only.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.6, 6.2), dpi=240)
    for cid in [0, 1, 2, 3, 4]:
        sub = df[df["truth"] == cid]
        ok = sub["correct"].to_numpy() == 1
        ax.scatter(
            sub.loc[ok, "tsne1"], sub.loc[ok, "tsne2"],
            s=42, color=COLORS[cid], marker="o", alpha=0.86,
            edgecolors="black", linewidths=0.35,
        )
        if (~ok).any():
            ax.scatter(
                sub.loc[~ok, "tsne1"], sub.loc[~ok, "tsne2"],
                s=72, color=COLORS[cid], marker="X", alpha=0.95,
                edgecolors="black", linewidths=0.5,
            )

    class_handles = [
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor=COLORS[i],
               markeredgecolor="black", markeredgewidth=0.35, markersize=7, label=CLASS_LABELS[i])
        for i in [0, 1, 2, 3, 4]
    ]
    result_handles = [
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor="#808080",
               markeredgecolor="black", markeredgewidth=0.35, markersize=7, label="Correct"),
        Line2D([0], [0], marker="X", linestyle="", markerfacecolor="#808080",
               markeredgecolor="black", markeredgewidth=0.5, markersize=7, label="Misclassified"),
    ]
    leg1 = ax.legend(handles=class_handles, title="True class", fontsize=8, title_fontsize=8, loc="upper left", frameon=True)
    ax.add_artist(leg1)
    ax.legend(handles=result_handles, title="Detection result", fontsize=8, title_fontsize=8, loc="lower right", frameon=True)
    ax.set_title("100Ah t-SNE of ESC Detection Features")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.text(
        0.02, 0.015, "All 100Ah samples use public placeholder paths under data/100Ah",
        transform=ax.transAxes, fontsize=7.5, color="#444444",
        bbox=dict(facecolor="white", edgecolor="#BBBBBB", alpha=0.82, boxstyle="round,pad=0.25"),
    )
    ax.grid(alpha=0.15)
    fig.tight_layout()
    out = FIGURES / "SCI_v5_tsne_100Ah_detection_only.png"
    fig.savefig(out)
    # Also replace the previous 100Ah t-SNE, because the old source-type legend was misleading for this domain.
    fig.savefig(FIGURES / "SCI_v5_tsne_100Ah.png")
    plt.close(fig)
    print({
        "png": str(out),
        "csv": str(TABLES / "SCI_v5_tsne_100Ah_detection_only.csv"),
        "n": int(len(df)),
        "all_from_public_100Ah_placeholder": bool(df["file"].astype(str).str.startswith("data/100Ah/").all()),
        "accuracy": float(df["correct"].mean()),
    })


if __name__ == "__main__":
    main()
