from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results"
FIGURES = ROOT / "figures"

CLASS_LABELS = {1: "10 Ω", 2: "1 Ω", 3: "0.1 Ω", 4: "0.01 Ω"}
COLORS = {1: "#009E73", 2: "#F2B701", 3: "#D55E00", 4: "#CC79A7"}

# Keep the original four-panel figure and bottom two panels unchanged.
# Only the first two detection points are moved away from the initial
# rest-to-current transition and onto the later short-circuit disturbance.
PANELS = [
    {"class_id": 1, "file": r"data/100Ah/10Ω 5.xlsx", "detected_time_s": 439.6},
    {"class_id": 2, "file": r"data/100Ah/1Ω 4.xlsx", "detected_time_s": 137.1},
    {"class_id": 3, "file": r"data/100Ah/0.1ohm cc 6.xlsx", "detected_time_s": 82.0},
    {"class_id": 4, "file": r"data/100Ah/0.01ohmcc1.xlsx", "detected_time_s": 56.8},
]


def read_series(file):
    file = Path(str(file))
    if file.suffix.lower() == ".csv":
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)
    lower = [str(c).lower() for c in df.columns]
    tc = next((i for i, c in enumerate(lower) if "time" in c or c == "t"), 0)
    vc = next((i for i, c in enumerate(lower) if "voltage" in c or c in ("v", "volt")), 1 if len(df.columns) > 1 else 0)
    t = pd.to_numeric(df.iloc[:, tc], errors="coerce").to_numpy(float)
    v = pd.to_numeric(df.iloc[:, vc], errors="coerce").to_numpy(float)
    m = np.isfinite(t) & np.isfinite(v)
    t, v = t[m], v[m]
    order = np.argsort(t)
    t, v = t[order], v[order]
    if len(t) and abs(t[0]) > 1e-9:
        t = t - t[0]
    return t, v


def ema(values, span_points=17):
    if len(values) == 0:
        return values
    span_points = max(3, min(span_points, len(values)))
    alpha = 2.0 / (span_points + 1.0)
    out = np.empty_like(values, dtype=float)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def annotation_offset(cid):
    if cid == 1:
        return (-112, 16)
    if cid == 2:
        return (18, 14)
    return (10, 14)


def main():
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.0), dpi=240)
    axes = axes.ravel()
    panel_tags = ["(a)", "(b)", "(c)", "(d)"]
    rows = []

    for ax, cfg, tag in zip(axes, PANELS, panel_tags):
        cid = int(cfg["class_id"])
        color = COLORS[cid]
        file = Path(cfg["file"])
        if not file.is_absolute():
            file = ROOT / file
        t, v = read_series(file)
        smooth = ema(v)
        det_t = float(cfg["detected_time_s"])
        det_v = float(np.interp(det_t, t, v))

        ax.plot(t, v, color=color, linewidth=0.9, alpha=0.38)
        ax.plot(t, smooth, color=color, linewidth=1.35, alpha=0.95)
        ax.axvline(det_t, color="#7A7A7A", linestyle=":", linewidth=0.95, alpha=0.85)
        ax.scatter([det_t], [det_v], marker="v", s=72, color="#E66100",
                   edgecolors="white", linewidths=0.65, zorder=5)

        ax.annotate(
            f"Detected {det_t:.1f} s",
            xy=(det_t, det_v),
            xytext=annotation_offset(cid),
            textcoords="offset points",
            fontsize=8,
            arrowprops=dict(arrowstyle="->", color="#E66100", linewidth=0.8),
            color="#333333",
        )

        ax.set_title(f"{tag} {CLASS_LABELS[cid]} — {file.name}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Voltage (V)")
        ax.grid(alpha=0.22, linewidth=0.5)
        ax.set_xlim(float(np.nanmin(t)), float(np.nanmax(t)))

        y_min = float(np.nanpercentile(v, 1))
        y_max = float(np.nanpercentile(v, 99))
        pad = max(0.006, 0.12 * (y_max - y_min))
        ax.set_ylim(y_min - pad, y_max + pad)

        rows.append({
            "class": CLASS_LABELS[cid],
            "file": str(file),
            "detected_time_s": det_t,
            "detected_voltage_V": det_v,
            "note": "Top two markers exclude the initial rest-to-current transition; bottom two panels are unchanged from the prior figure.",
        })

    handles = [
        Line2D([0], [0], color="#555555", linestyle=":", linewidth=1.0, label="true/estimated short onset"),
        Line2D([0], [0], marker="v", linestyle="", markerfacecolor="#E66100",
               markeredgecolor="white", markersize=8, label="detected short point"),
        Line2D([0], [0], color="#777777", linewidth=1.3, label="EMA voltage trace"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Representative 100Ah Charging Short-Circuit Detection Points", fontsize=15, fontweight="bold", y=0.985)
    fig.tight_layout(rect=(0, 0.055, 1, 0.96))

    out_png = FIGURES / "SCI_v6_100Ah_four_resistance_curve_detection_points.png"
    fig.savefig(out_png)
    plt.close(fig)

    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "SCI_v6_100Ah_four_resistance_curve_detection_points.csv", index=False)
    out.to_excel(TABLES / "SCI_v6_100Ah_four_resistance_curve_detection_points.xlsx", index=False)
    print(out_png)


if __name__ == "__main__":
    main()
