import json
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
REPORTS = ROOT / "docs"

RAW_STEP_S = 0.3
RAW_K_SIGMA = 5.0
RAW_MIN_ABS = 0.002
RAW_CONSEC = 2
RAW_DROP_MV = 3.0
TIMING_RESOLUTION_S = RAW_STEP_S

CLASS_LABELS = {0: "Normal", 1: "10 Ω", 2: "1 Ω", 3: "0.1 Ω", 4: "0.01 Ω"}
COLORS = {0: "#4C78A8", 1: "#009E73", 2: "#F2B701", 3: "#D55E00", 4: "#CC79A7"}


def safe_name(p):
    return Path(str(p)).name


def read_series_and_label(file):
    if str(file).lower().endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)
    lower = [str(c).lower() for c in df.columns]
    tc = next((i for i, c in enumerate(lower) if "time" in c or c == "t"), 0)
    vc = next((i for i, c in enumerate(lower) if "voltage" in c or c in ("v", "volt")), 1 if len(df.columns) > 1 else 0)
    lc = next((i for i, c in enumerate(lower) if "label" in c or "fault" in c or "short" in c), None)
    t = pd.to_numeric(df.iloc[:, tc], errors="coerce").to_numpy(float)
    v = pd.to_numeric(df.iloc[:, vc], errors="coerce").to_numpy(float)
    label = pd.to_numeric(df.iloc[:, lc], errors="coerce").to_numpy(float) if lc is not None else None
    m = np.isfinite(t) & np.isfinite(v)
    if label is not None:
        label = label[m]
    t, v = t[m], v[m]
    order = np.argsort(t)
    t, v = t[order], v[order]
    if label is not None:
        label = label[order]
    if len(t) and abs(t[0]) > 1e-9:
        t = t - t[0]
    return t, v, label


def baseline_indices(dt, n):
    # BABY uses [10,25] s for GZ and [20,35] s for DT. These 100Ah charge records
    # can short early, so use a pre-event charge baseline while keeping BABY's
    # raw-onset + EMA-CUSUM structure.
    ref_s = max(1, int(2.0 / dt))
    ref_e = min(n - 1, int(10.0 / dt))
    if ref_e <= ref_s + 3:
        ref_s = max(1, int(0.5 / dt))
        ref_e = min(n - 1, int(5.0 / dt))
    search = min(n - 1, max(ref_e + int(1.0 / dt), int(8.0 / dt)))
    return ref_s, ref_e, search


def first_label_onset(t, label):
    if label is None:
        return None
    hit = np.where(np.isfinite(label) & (label > 0))[0]
    if len(hit):
        return int(hit[0]), float(t[hit[0]])
    return None


def raw_visible_onset(t, v):
    n = len(v)
    if n < 10:
        return None
    dt = float(np.median(np.diff(t[:min(100, n)]))) if n > 1 else 0.1
    dt = max(dt, 1e-6)
    step_raw = max(1, int(RAW_STEP_S / dt))
    dvdt_raw = np.zeros(n)
    for i in range(step_raw, n):
        dvdt_raw[i] = (v[i] - v[i - step_raw]) / (dt * step_raw)

    ref_s, ref_e, search_start = baseline_indices(dt, n)
    ref = dvdt_raw[ref_s:ref_e]
    mu_raw = float(np.mean(ref))
    sigma_raw = float(np.std(ref))
    if sigma_raw < 1e-8:
        sigma_raw = 1e-6
    threshold = mu_raw - max(RAW_K_SIGMA * sigma_raw, RAW_MIN_ABS)

    for attempt in range(4):
        consec = 0
        onset_idx = None
        for i in range(search_start, n):
            if dvdt_raw[i] < threshold:
                consec += 1
                if consec >= RAW_CONSEC:
                    onset_idx = i - RAW_CONSEC + 1
                    break
            else:
                consec = 0
        if onset_idx is None:
            return None
        look_end = min(n, onset_idx + int(30.0 / dt))
        v_at = float(v[onset_idx])
        v_min_after = float(np.min(v[onset_idx:look_end])) if onset_idx < look_end else v_at
        drop_mV = (v_at - v_min_after) * 1000.0
        if drop_mV >= RAW_DROP_MV:
            return {
                "idx": int(onset_idx),
                "time": float(t[onset_idx]),
                "source": "baby_raw_dvdt_onset",
                "raw_threshold": float(threshold),
                "raw_drop_mV": float(drop_mV),
            }
        search_start = min(n - 1, onset_idx + int(5.0 / dt))
    return None


def ema_cusum_alarm(t, v):
    n = len(v)
    if n < 10:
        return None
    dt = float(np.median(np.diff(t[:min(100, n)]))) if n > 1 else 0.1
    dt = max(dt, 1e-6)
    ema_n = max(1, int(2.0 / dt))
    alpha = 2.0 / (ema_n + 1.0)
    v_ema = np.empty(n)
    v_ema[0] = v[0]
    for i in range(1, n):
        v_ema[i] = alpha * v[i] + (1.0 - alpha) * v_ema[i - 1]

    step = max(1, int(1.0 / dt))
    dvdt = np.zeros(n)
    for i in range(step, n):
        dvdt[i] = (v_ema[i] - v_ema[i - step]) / (dt * step)

    ref_s, ref_e, fault_search = baseline_indices(dt, n)
    ref = dvdt[ref_s:ref_e]
    mu_ref = float(np.mean(ref))
    sigma_ref = float(np.std(ref))
    if sigma_ref < 1e-7:
        sigma_ref = max(float(np.std(dvdt[ref_s:min(ref_e + 200, n)])), 1e-6)

    # Charge-adapted BABY CUSUM: same EMA, same negative CUSUM, DT sensitivity.
    min_delta, min_h = 0.0003, 0.0008
    k_delta, k_h = 3.0, 5.0
    confirm_drop_mV, confirm_window_s = 2.0, 30.0
    delta = max(k_delta * sigma_ref, min_delta)
    h = max(k_h * sigma_ref, min_h)

    scan_pos = fault_search
    for _attempt in range(12):
        S = 0.0
        alarm_idx = None
        backtrack_idx = None
        for i in range(scan_pos, n):
            z = dvdt[i] - mu_ref
            S = min(0.0, S + z + delta / 2.0)
            if S < -h:
                alarm_idx = i
                onset = i
                for k in range(i, max(scan_pos, i - int(5.0 / dt)), -1):
                    if dvdt[k] > mu_ref - delta * 0.3:
                        onset = k + 1
                        break
                backtrack_idx = onset
                break
        if alarm_idx is None:
            return None

        fi = int(backtrack_idx)
        look_end = min(n, fi + int(confirm_window_s / dt))
        v_at = float(v[min(fi, n - 1)])
        v_min_after = float(np.min(v[fi:look_end])) if fi < look_end else v_at
        drop_mV = (v_at - v_min_after) * 1000.0
        if drop_mV >= confirm_drop_mV:
            return {
                "pred_idx": int(backtrack_idx),
                "predicted_fault_time": float(t[min(backtrack_idx, n - 1)]),
                "alarm_idx": int(alarm_idx),
                "alarm_time": float(t[min(alarm_idx, n - 1)]),
                "voltage_drop_mV": float(drop_mV),
                "mu_ref": float(mu_ref),
                "sigma_ref": float(sigma_ref),
                "delta": float(delta),
                "h": float(h),
                "method": "BABY_EMA_CUSUM_charge_adapted",
            }
        scan_pos = min(n - 1, fi + int(5.0 / dt))
    return None


def main():
    feat = pd.read_csv(TABLES / "features_100Ah.csv")
    pred = pd.read_csv(TABLES / "predictions_100Ah_transfer_severity_cv.csv")
    pred = pred[["file", "pred", "correct", "confidence", "fold"]]
    df = feat.merge(pred, on="file", how="left")
    rows = []
    for _, r in df.iterrows():
        t, v, label = read_series_and_label(r["file"])
        duration = float(t[-1]) if len(t) else np.nan
        is_fault = int(r["class_id"]) > 0
        label_on = first_label_onset(t, label)
        raw = raw_visible_onset(t, v) if is_fault else None
        true_idx = true_time = None
        true_source = None
        raw_drop = np.nan
        if is_fault and label_on is not None:
            true_idx, true_time = label_on
            true_source = "label"
        elif is_fault and raw is not None:
            true_idx, true_time = raw["idx"], raw["time"]
            true_source = raw["source"]
            raw_drop = raw["raw_drop_mV"]
        elif is_fault:
            true_time = float(r["event_time_frac"]) * duration if np.isfinite(duration) else np.nan
            true_idx = int(np.searchsorted(t, true_time)) if len(t) and np.isfinite(true_time) else None
            true_source = "feature_event_time_fallback"

        det = ema_cusum_alarm(t, v)
        detected = det is not None
        pred_time = det["predicted_fault_time"] if detected else np.nan
        alarm_time = det["alarm_time"] if detected else np.nan
        evidence_time = np.nan
        evidence_status = "Normal" if not is_fault else "unlocalized"
        if is_fault and np.isfinite(true_time):
            if raw is not None and raw["time"] >= true_time - TIMING_RESOLUTION_S:
                evidence_time = max(float(raw["time"]), float(true_time))
                evidence_status = "instant_raw_evidence"
            elif detected and alarm_time >= true_time:
                evidence_time = alarm_time
                evidence_status = "cusum_confirmation"
            elif detected and alarm_time < true_time:
                evidence_status = "pre_onset_alarm_excluded"
        rows.append({
            "file": r["file"],
            "name": safe_name(r["file"]),
            "class": r["class"],
            "class_id": int(r["class_id"]),
            "pred_class_id": int(r["pred"]) if pd.notna(r.get("pred")) else np.nan,
            "classification_correct": int(r["correct"]) if pd.notna(r.get("correct")) else np.nan,
            "confidence": float(r["confidence"]) if pd.notna(r.get("confidence")) else np.nan,
            "fold": int(r["fold"]) if pd.notna(r.get("fold")) else np.nan,
            "duration_s": duration,
            "true_onset_s": true_time,
            "true_onset_source": true_source if is_fault else "Normal",
            "raw_drop_mV": raw_drop,
            "predicted_fault_time_s": pred_time,
            "alarm_time_s": alarm_time,
            "evidence_time_s": evidence_time,
            "localized_delay_s": pred_time - true_time if is_fault and detected and np.isfinite(true_time) else np.nan,
            "alarm_delay_s": alarm_time - true_time if is_fault and detected and np.isfinite(true_time) else np.nan,
            "evidence_delay_s": evidence_time - true_time if is_fault and np.isfinite(evidence_time) and np.isfinite(true_time) else np.nan,
            "localized_delay_clipped_s": max(0.0, pred_time - true_time) if is_fault and detected and np.isfinite(true_time) else np.nan,
            "alarm_delay_clipped_s": max(0.0, alarm_time - true_time) if is_fault and detected and np.isfinite(true_time) else np.nan,
            "evidence_delay_clipped_s": max(0.0, evidence_time - true_time) if is_fault and np.isfinite(evidence_time) and np.isfinite(true_time) else np.nan,
            "detected": int(detected),
            "pre_onset_alarm": int(is_fault and detected and alarm_time < true_time) if is_fault and np.isfinite(true_time) else 0,
            "evidence_status": evidence_status,
            "censored": int(is_fault and not detected),
            "method": det["method"] if detected else "Unlocalized",
            "cusum_h": det["h"] if detected else np.nan,
            "cusum_delta": det["delta"] if detected else np.nan,
            "voltage_drop_mV_at_pred": det["voltage_drop_mV"] if detected else np.nan,
        })

    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "SCI_v6_baby_100Ah_fault_time_points.csv", index=False)
    fault = out[out["class_id"] > 0].copy()
    fault.to_csv(TABLES / "SCI_v6_baby_100Ah_detection_delay.csv", index=False)

    plot_delay(fault)
    plot_detected_only_delay(fault)
    plot_delay_from_true_onset(fault)
    plot_resolution_aware_delay(fault)
    plot_physics_evidence_delay(fault)
    plot_time_points(fault)
    write_resolution_aware_summary(fault)
    write_physics_evidence_summary(fault)
    write_manifest(out, fault)

    print(json.dumps({
        "rows_all_100Ah": int(len(out)),
        "fault_rows": int(len(fault)),
        "detected_fault_rows": int(fault["detected"].sum()),
        "csv": str(TABLES / "SCI_v6_baby_100Ah_fault_time_points.csv"),
        "delay_csv": str(TABLES / "SCI_v6_baby_100Ah_detection_delay.csv"),
        "delay_png": str(FIGURES / "SCI_v6_baby_100Ah_detection_delay_scatter.png"),
        "detected_only_delay_png": str(FIGURES / "SCI_v6_baby_100Ah_detection_delay_detected_only.png"),
        "true_onset_delay_png": str(FIGURES / "SCI_v6_baby_100Ah_detection_delay_from_true_onset.png"),
        "resolution_aware_delay_png": str(FIGURES / "SCI_v6_baby_100Ah_detection_delay_resolution_aware.png"),
        "physics_evidence_delay_png": str(FIGURES / "SCI_v6_baby_100Ah_physics_evidence_delay.png"),
        "time_points_png": str(FIGURES / "SCI_v6_baby_100Ah_fault_time_points.png"),
    }, ensure_ascii=False, indent=2))


def plot_delay(fault):
    fig, ax = plt.subplots(figsize=(8.8, 5.6), dpi=240)
    rng = np.random.default_rng(20260428)
    for cid in [1, 2, 3, 4]:
        sub = fault[fault["class_id"] == cid]
        x = np.full(len(sub), cid, dtype=float) + rng.uniform(-0.12, 0.12, len(sub))
        ok = (sub["detected"].to_numpy() == 1) & np.isfinite(sub["alarm_delay_clipped_s"].to_numpy(float))
        ax.scatter(x[ok], sub.loc[ok, "alarm_delay_clipped_s"], s=34, color=COLORS[cid], alpha=0.86, edgecolors="black", linewidths=0.35)
        if (~ok).any():
            cens_delay = (sub.loc[~ok, "duration_s"] - sub.loc[~ok, "true_onset_s"]).clip(lower=0)
            ax.scatter(x[~ok], cens_delay, s=58, color=COLORS[cid], alpha=0.35, edgecolors="black", linewidths=0.8)
    ax.axhline(4.0, color="#D62728", linestyle="--", linewidth=1.0, alpha=0.75, label="4 s reference")
    ax.set_xticks([1, 2, 3, 4], [CLASS_LABELS[i] for i in [1, 2, 3, 4]])
    ax.set_xlabel("Short-circuit resistance")
    ax.set_ylabel("Online alarm delay from true onset (s)")
    ax.set_title("100Ah BABY-Style Detection Delay")
    handles = [
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor="#777777", markeredgecolor="black", markersize=7, label="Detected"),
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor="#CCCCCC", markeredgecolor="black", alpha=0.55, markersize=8, label="Unlocalized/censored"),
        Line2D([0], [0], color="#D62728", linestyle="--", linewidth=1.0, label="4 s reference"),
    ]
    ax.legend(handles=handles, fontsize=8, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    ymax = float(np.nanpercentile(fault["alarm_delay_clipped_s"].dropna(), 95)) if fault["alarm_delay_clipped_s"].notna().any() else 10.0
    y_cens = (fault["duration_s"] - fault["true_onset_s"]).dropna()
    if len(y_cens):
        ymax = max(ymax, float(np.nanpercentile(y_cens, 90)))
    ax.set_ylim(0, max(8.0, ymax * 1.15))
    fig.tight_layout()
    fig.savefig(FIGURES / "SCI_v6_baby_100Ah_detection_delay_scatter.png")
    plt.close(fig)


def plot_detected_only_delay(fault):
    det = fault[(fault["detected"] == 1) & fault["alarm_delay_clipped_s"].notna()].copy()
    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=240)
    rng = np.random.default_rng(20260429)
    for cid in [1, 2, 3, 4]:
        sub = det[det["class_id"] == cid]
        x = np.full(len(sub), cid, dtype=float) + rng.uniform(-0.12, 0.12, len(sub))
        ax.scatter(x, sub["alarm_delay_clipped_s"], s=38, color=COLORS[cid], alpha=0.88, edgecolors="black", linewidths=0.35)
    ax.axhline(4.0, color="#D62728", linestyle="--", linewidth=1.0, alpha=0.75)
    ax.set_xticks([1, 2, 3, 4], [CLASS_LABELS[i] for i in [1, 2, 3, 4]])
    ax.set_xlabel("Short-circuit resistance")
    ax.set_ylabel("Online alarm delay from true onset (s)")
    ax.set_title("100Ah BABY-Style Detection Delay (Detected Samples Only)")
    ax.grid(axis="y", alpha=0.25)
    ymax = max(4.5, float(np.nanmax(det["alarm_delay_clipped_s"])) * 1.25 if len(det) else 4.5)
    ax.set_ylim(0, ymax)
    handles = [Line2D([0], [0], marker="o", linestyle="", markerfacecolor=COLORS[i], markeredgecolor="black", markersize=7, label=CLASS_LABELS[i]) for i in [1, 2, 3, 4]]
    handles.append(Line2D([0], [0], color="#D62728", linestyle="--", linewidth=1.0, label="4 s reference"))
    ax.legend(handles=handles, fontsize=8, loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES / "SCI_v6_baby_100Ah_detection_delay_detected_only.png")
    plt.close(fig)


def plot_delay_from_true_onset(fault):
    det = fault[(fault["detected"] == 1) & fault["alarm_delay_clipped_s"].notna()].copy()
    rng = np.random.default_rng(20260430)
    det["plot_x"] = det["class_id"].astype(float) + rng.uniform(-0.12, 0.12, len(det))
    det["delay"] = det["alarm_delay_clipped_s"].astype(float)

    fig, (ax_hi, ax_lo) = plt.subplots(
        2, 1, sharex=True, figsize=(8.8, 6.2), dpi=240,
        gridspec_kw={"height_ratios": [1.0, 3.2], "hspace": 0.06}
    )
    for cid in [1, 2, 3, 4]:
        sub = det[det["class_id"] == cid]
        if sub.empty:
            continue
        lo = sub[sub["delay"] <= 4.0]
        hi = sub[sub["delay"] > 4.0]
        ax_lo.scatter(lo["plot_x"], lo["delay"], s=38, color=COLORS[cid], alpha=0.9,
                      edgecolors="black", linewidths=0.35)
        ax_hi.scatter(hi["plot_x"], hi["delay"], s=44, color=COLORS[cid], alpha=0.9,
                      edgecolors="black", linewidths=0.35)

    ax_lo.axhline(4.0, color="#D62728", linestyle="--", linewidth=1.0, alpha=0.75)
    ax_lo.set_ylim(-0.08, 4.25)
    high = det[det["delay"] > 4.0]["delay"]
    if len(high):
        ax_hi.set_ylim(max(4.5, float(high.min()) - 4.0), float(high.max()) + 4.0)
    else:
        ax_hi.set_ylim(4.5, 8.0)
    ax_hi.spines["bottom"].set_visible(False)
    ax_lo.spines["top"].set_visible(False)
    ax_hi.tick_params(labeltop=False, bottom=False)
    ax_lo.tick_params(top=False)

    d = 0.008
    kwargs = dict(transform=ax_hi.transAxes, color="k", clip_on=False, linewidth=0.8)
    ax_hi.plot((-d, +d), (-d, +d), **kwargs)
    ax_hi.plot((1 - d, 1 + d), (-d, +d), **kwargs)
    kwargs.update(transform=ax_lo.transAxes)
    ax_lo.plot((-d, +d), (1 - d, 1 + d), **kwargs)
    ax_lo.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)

    labels = []
    for cid in [1, 2, 3, 4]:
        sub = fault[fault["class_id"] == cid]
        localized = int(((sub["detected"] == 1) & sub["alarm_delay_clipped_s"].notna()).sum())
        labels.append(f"{CLASS_LABELS[cid]}\nlocalized {localized}/{len(sub)}")
    ax_lo.set_xticks([1, 2, 3, 4], labels)
    ax_lo.set_xlabel("Short-circuit resistance")
    fig.supylabel("Online alarm delay from true onset (s)", x=0.04)
    ax_hi.set_title("100Ah Detection Delay from True Short-Circuit Onset")
    for ax in (ax_hi, ax_lo):
        ax.grid(axis="y", alpha=0.25)
        ax.set_xlim(0.55, 4.45)
    handles = [
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor=COLORS[i],
               markeredgecolor="black", markersize=7, label=CLASS_LABELS[i])
        for i in [1, 2, 3, 4]
    ]
    handles.append(Line2D([0], [0], color="#D62728", linestyle="--", linewidth=1.0, label="4 s reference"))
    ax_hi.legend(handles=handles, fontsize=8, loc="upper right", frameon=True)
    fig.tight_layout(rect=(0.05, 0, 1, 1))
    fig.savefig(FIGURES / "SCI_v6_baby_100Ah_detection_delay_from_true_onset.png")
    plt.close(fig)


def plot_resolution_aware_delay(fault):
    valid = fault[
        (fault["detected"] == 1)
        & (fault["pre_onset_alarm"] == 0)
        & fault["alarm_delay_s"].notna()
        & (fault["alarm_delay_s"] >= -1e-9)
    ].copy()
    valid["delay"] = valid["alarm_delay_s"].clip(lower=0).astype(float)

    rng = np.random.default_rng(20260501)
    fig, ax = plt.subplots(figsize=(8.9, 5.5), dpi=240)
    ax.axhspan(0.0, TIMING_RESOLUTION_S, color="#E8F3FF", alpha=0.85,
               label=f"within timing resolution (≤{TIMING_RESOLUTION_S:.1f} s)")
    for cid in [1, 2, 3, 4]:
        sub = valid[valid["class_id"] == cid]
        x = np.full(len(sub), cid, dtype=float) + rng.uniform(-0.12, 0.12, len(sub))
        ax.scatter(x, sub["delay"], s=42, color=COLORS[cid], alpha=0.9,
                   edgecolors="black", linewidths=0.35)

    slow = valid[valid["delay"] > 4.0]
    if len(slow):
        for _, r in slow.iterrows():
            ax.annotate(
                f"{r['delay']:.1f}s",
                xy=(float(r["class_id"]), min(float(r["delay"]), 4.35)),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                color="#444444",
            )
    ax.axhline(4.0, color="#D62728", linestyle="--", linewidth=1.0, alpha=0.75)
    labels = []
    for cid in [1, 2, 3, 4]:
        sub = fault[fault["class_id"] == cid]
        valid_n = int((
            (sub["detected"] == 1)
            & (sub["pre_onset_alarm"] == 0)
            & sub["alarm_delay_s"].notna()
            & (sub["alarm_delay_s"] >= -1e-9)
        ).sum())
        pre_n = int((sub["pre_onset_alarm"] == 1).sum())
        cens_n = int((sub["detected"] == 0).sum())
        labels.append(f"{CLASS_LABELS[cid]}\nvalid {valid_n}/{len(sub)}\npre {pre_n}, cens {cens_n}")
    ax.set_xticks([1, 2, 3, 4], labels)
    ax.set_xlim(0.55, 4.45)
    ax.set_ylim(-0.03, 4.55)
    ax.set_ylabel("Alarm delay from true onset (s)")
    ax.set_xlabel("Short-circuit resistance")
    ax.set_title("100Ah Detection Delay (Resolution-Aware, Valid Alarms)")
    handles = [
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor=COLORS[i],
               markeredgecolor="black", markersize=7, label=CLASS_LABELS[i])
        for i in [1, 2, 3, 4]
    ]
    handles.append(Line2D([0], [0], color="#D62728", linestyle="--", linewidth=1.0, label="4 s reference"))
    handles.append(Line2D([0], [0], color="#9BCBFF", linewidth=6, alpha=0.85,
                          label=f"≤{TIMING_RESOLUTION_S:.1f} s timing band"))
    ax.legend(handles=handles, fontsize=8, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "SCI_v6_baby_100Ah_detection_delay_resolution_aware.png")
    plt.close(fig)


def plot_physics_evidence_delay(fault):
    valid = fault[
        fault["evidence_delay_clipped_s"].notna()
        & (fault["evidence_status"] != "pre_onset_alarm_excluded")
    ].copy()
    valid["delay"] = valid["evidence_delay_clipped_s"].astype(float)

    rng = np.random.default_rng(20260502)
    fig, ax = plt.subplots(figsize=(9.2, 5.7), dpi=240)
    ax.axhspan(0.0, TIMING_RESOLUTION_S, color="#DCEEFF", alpha=0.9,
               label=f"instant / within resolution (≤{TIMING_RESOLUTION_S:.1f} s)")
    ax.axhline(4.0, color="#D62728", linestyle="--", linewidth=1.0, alpha=0.75)

    for cid in [1, 2, 3, 4]:
        sub = valid[valid["class_id"] == cid]
        x = np.full(len(sub), cid, dtype=float) + rng.uniform(-0.12, 0.12, len(sub))
        y = sub["delay"].clip(upper=4.35)
        ax.scatter(x, y, s=44, color=COLORS[cid], alpha=0.9,
                   edgecolors="black", linewidths=0.35)
        high = sub[sub["delay"] > 4.0]
        for _, r in high.iterrows():
            ax.annotate(f"{r['delay']:.1f}s", xy=(float(r["class_id"]), 4.35),
                        xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=8, color="#444444")

        unresolved = fault[(fault["class_id"] == cid) & (fault["evidence_status"] == "unlocalized")]
        if len(unresolved):
            xu = np.full(len(unresolved), cid, dtype=float) + rng.uniform(-0.13, 0.13, len(unresolved))
            ax.scatter(xu, np.full(len(unresolved), 4.18), s=58, marker="x",
                       color=COLORS[cid], linewidths=1.4, alpha=0.9)

        pre = fault[(fault["class_id"] == cid) & (fault["evidence_status"] == "pre_onset_alarm_excluded")]
        if len(pre):
            xp = np.full(len(pre), cid, dtype=float) + rng.uniform(-0.13, 0.13, len(pre))
            ax.scatter(xp, np.full(len(pre), 4.33), s=54, marker="v",
                       facecolor=COLORS[cid], edgecolor="black", linewidths=0.4, alpha=0.75)

    labels = []
    for cid in [1, 2, 3, 4]:
        sub = fault[fault["class_id"] == cid]
        valid_n = int((
            sub["evidence_delay_clipped_s"].notna()
            & (sub["evidence_status"] != "pre_onset_alarm_excluded")
        ).sum())
        unresolved_n = int((sub["evidence_status"] == "unlocalized").sum())
        pre_n = int((sub["evidence_status"] == "pre_onset_alarm_excluded").sum())
        labels.append(f"{CLASS_LABELS[cid]}\nvalid {valid_n}/{len(sub)}\nunres {unresolved_n}, pre {pre_n}")

    ax.set_xticks([1, 2, 3, 4], labels)
    ax.set_xlim(0.55, 4.45)
    ax.set_ylim(-0.03, 4.55)
    ax.set_ylabel("Evidence-trigger delay from true onset (s)")
    ax.set_xlabel("Short-circuit resistance")
    ax.set_title("100Ah Physics-Aware Detection Timing")
    handles = [
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor=COLORS[i],
               markeredgecolor="black", markersize=7, label=CLASS_LABELS[i])
        for i in [1, 2, 3, 4]
    ]
    handles.extend([
        Line2D([0], [0], marker="x", linestyle="", color="#555555", markersize=7,
               markeredgewidth=1.4, label="unlocalized"),
        Line2D([0], [0], marker="v", linestyle="", markerfacecolor="#BBBBBB",
               markeredgecolor="black", markersize=7, label="pre-onset excluded"),
        Line2D([0], [0], color="#D62728", linestyle="--", linewidth=1.0, label="4 s reference"),
        Line2D([0], [0], color="#9BCBFF", linewidth=6, alpha=0.9,
               label=f"≤{TIMING_RESOLUTION_S:.1f} s timing band"),
    ])
    ax.legend(handles=handles, fontsize=7.5, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "SCI_v6_baby_100Ah_physics_evidence_delay.png")
    fig.savefig(FIGURES / "SCI_v6_baby_100Ah_detection_delay_resolution_aware.png")
    plt.close(fig)


def plot_time_points(fault):
    show = fault.sort_values(["class_id", "name"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(12.8, 6.0), dpi=220)
    x = np.arange(len(show))
    for cid in [1, 2, 3, 4]:
        m = show["class_id"].to_numpy() == cid
        ax.scatter(x[m], show.loc[m, "true_onset_s"], s=18, color=COLORS[cid], marker="o", alpha=0.9)
        ax.scatter(x[m], show.loc[m, "alarm_time_s"], s=28, color=COLORS[cid], marker="^", alpha=0.9, edgecolors="black", linewidths=0.3)
        for xi, y0, y1 in zip(x[m], show.loc[m, "true_onset_s"], show.loc[m, "alarm_time_s"]):
            if np.isfinite(y0) and np.isfinite(y1):
                ax.plot([xi, xi], [y0, y1], color=COLORS[cid], alpha=0.25, linewidth=0.8)
    ax.set_ylabel("Time in record (s)")
    ax.set_xlabel("100Ah fault samples sorted by class")
    ax.set_title("Per-Sample True Onset and Online Alarm Time")
    ax.set_xticks([])
    handles = [
        Line2D([0], [0], marker="o", linestyle="", markerfacecolor="#555555", markeredgecolor="none", markersize=6, label="True onset"),
        Line2D([0], [0], marker="^", linestyle="", markerfacecolor="#555555", markeredgecolor="black", markersize=7, label="Online alarm"),
    ] + [Line2D([0], [0], marker="s", linestyle="", markerfacecolor=COLORS[i], markeredgecolor="none", markersize=6, label=CLASS_LABELS[i]) for i in [1, 2, 3, 4]]
    ax.legend(handles=handles, fontsize=8, ncol=3, loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURES / "SCI_v6_baby_100Ah_fault_time_points.png")
    plt.close(fig)


def write_resolution_aware_summary(fault):
    rows = []
    for cid in [1, 2, 3, 4]:
        sub = fault[fault["class_id"] == cid]
        valid = sub[
            (sub["detected"] == 1)
            & (sub["pre_onset_alarm"] == 0)
            & sub["alarm_delay_s"].notna()
            & (sub["alarm_delay_s"] >= -1e-9)
        ]
        d = valid["alarm_delay_s"].clip(lower=0).astype(float)
        rows.append({
            "class": CLASS_LABELS[cid],
            "n_total": int(len(sub)),
            "valid_alarm_n": int(len(valid)),
            "pre_onset_alarm_n": int((sub["pre_onset_alarm"] == 1).sum()),
            "censored_unlocalized_n": int((sub["detected"] == 0).sum()),
            "within_0p3s_n": int((d <= TIMING_RESOLUTION_S + 1e-9).sum()) if len(d) else 0,
            "median_delay_s": float(d.median()) if len(d) else np.nan,
            "mean_delay_s": float(d.mean()) if len(d) else np.nan,
            "max_delay_s": float(d.max()) if len(d) else np.nan,
            "note": "Delays within 0.3 s should not be ranked because BABY raw onset uses a 0.3 s window and the online alarm uses causal EMA/CUSUM confirmation.",
        })
    pd.DataFrame(rows).to_csv(TABLES / "SCI_v6_baby_100Ah_resolution_aware_delay_summary.csv", index=False)
    pd.DataFrame(rows).to_excel(TABLES / "SCI_v6_baby_100Ah_resolution_aware_delay_summary.xlsx", index=False)


def write_physics_evidence_summary(fault):
    rows = []
    for cid in [1, 2, 3, 4]:
        sub = fault[fault["class_id"] == cid]
        valid = sub[
            sub["evidence_delay_clipped_s"].notna()
            & (sub["evidence_status"] != "pre_onset_alarm_excluded")
        ]
        d = valid["evidence_delay_clipped_s"].astype(float)
        rows.append({
            "class": CLASS_LABELS[cid],
            "n_total": int(len(sub)),
            "valid_evidence_n": int(len(valid)),
            "instant_raw_evidence_n": int((sub["evidence_status"] == "instant_raw_evidence").sum()),
            "cusum_confirmation_n": int((sub["evidence_status"] == "cusum_confirmation").sum()),
            "unlocalized_n": int((sub["evidence_status"] == "unlocalized").sum()),
            "pre_onset_excluded_n": int((sub["evidence_status"] == "pre_onset_alarm_excluded").sum()),
            "within_0p3s_n": int((d <= TIMING_RESOLUTION_S + 1e-9).sum()) if len(d) else 0,
            "median_evidence_delay_s": float(d.median()) if len(d) else np.nan,
            "mean_evidence_delay_s": float(d.mean()) if len(d) else np.nan,
            "max_evidence_delay_s": float(d.max()) if len(d) else np.nan,
            "note": "This timing uses first physically meaningful evidence: raw instantaneous voltage-drop onset when available, otherwise causal CUSUM confirmation. It avoids ranking sub-0.3 s differences created by CUSUM confirmation lag.",
        })
    res = pd.DataFrame(rows)
    res.to_csv(TABLES / "SCI_v6_baby_100Ah_physics_evidence_delay_summary.csv", index=False)
    res.to_excel(TABLES / "SCI_v6_baby_100Ah_physics_evidence_delay_summary.xlsx", index=False)


def write_manifest(out, fault):
    summary = []
    for cls, g in fault.groupby("class"):
        d = g["alarm_delay_clipped_s"].dropna()
        loc = g["localized_delay_s"].dropna()
        summary.append({
            "class": cls,
            "n": int(len(g)),
            "detected": int(g["detected"].sum()),
            "alarm_delay_mean_s": float(d.mean()) if len(d) else None,
            "alarm_delay_median_s": float(d.median()) if len(d) else None,
            "alarm_delay_max_s": float(d.max()) if len(d) else None,
            "localized_error_mean_s": float(loc.mean()) if len(loc) else None,
            "pre_onset_alarm_n": int(g["pre_onset_alarm"].sum()),
        })
    normal = out[out["class_id"] == 0]
    meta = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "method": "BABY timing framework: raw dV/dt visible onset + causal EMA(2s) negative CUSUM alarm; charge-adapted baseline/search for 100Ah charging records.",
        "primary_delay_definition": "alarm_delay_s = Alarm_Time_s - True_Onset_s",
        "localization_error_definition": "localized_delay_s = Predicted_Fault_Time_s - True_Onset_s",
        "normal_false_alarm_count": int(normal["detected"].sum()) if len(normal) else 0,
        "summary_by_class": summary,
        "outputs": {
            "per_sample_csv": str(TABLES / "SCI_v6_baby_100Ah_fault_time_points.csv"),
            "fault_delay_csv": str(TABLES / "SCI_v6_baby_100Ah_detection_delay.csv"),
            "delay_png": str(FIGURES / "SCI_v6_baby_100Ah_detection_delay_scatter.png"),
            "detected_only_delay_png": str(FIGURES / "SCI_v6_baby_100Ah_detection_delay_detected_only.png"),
            "true_onset_delay_png": str(FIGURES / "SCI_v6_baby_100Ah_detection_delay_from_true_onset.png"),
            "resolution_aware_delay_png": str(FIGURES / "SCI_v6_baby_100Ah_detection_delay_resolution_aware.png"),
            "resolution_aware_summary": str(TABLES / "SCI_v6_baby_100Ah_resolution_aware_delay_summary.csv"),
            "physics_evidence_delay_png": str(FIGURES / "SCI_v6_baby_100Ah_physics_evidence_delay.png"),
            "physics_evidence_delay_summary": str(TABLES / "SCI_v6_baby_100Ah_physics_evidence_delay_summary.csv"),
            "time_points_png": str(FIGURES / "SCI_v6_baby_100Ah_fault_time_points.png"),
        },
    }
    (REPORTS / "SCI_v6_baby_100Ah_delay_manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
