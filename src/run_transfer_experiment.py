from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "src" / "legacy"
OUT = ROOT / "results" / os.environ.get("OUT_SUBDIR", "full_retrain_2026")
WORK = ROOT / "work" / "full_retrain_2026"

SOURCE_5 = Path(os.environ.get("SOURCE_5AH_DIR", "data/source_5Ah"))
TARGET_100 = Path(os.environ.get("TARGET_100AH_DIR", "data/target_100Ah"))
PUBLIC_ROOT = Path(os.environ.get("PUBLIC_DATA_DIR", "data/public"))

N_SEEDS = int(os.environ.get("N_SEEDS", "30"))
FORCE_REBUILD = os.environ.get("FORCE_REBUILD", "0").lower() in {"1", "true", "yes"}
REGIME_SET = os.environ.get("REGIME_SET", "core").lower()
SPEC_TARGET = float(os.environ.get("SPEC_TARGET", "0.93"))
RECALL_FLOOR = float(os.environ.get("RECALL_FLOOR", "0.88"))
ACC_TARGET = float(os.environ.get("ACC_TARGET", "0.95"))
HORIZONS = (50.0, 75.0, 100.0, 150.0, 250.0, 400.0)
LATE_HORIZON_MARGIN = float(os.environ.get("LATE_HORIZON_MARGIN", "0.0"))
LATE_HORIZON_START_S = float(os.environ.get("LATE_HORIZON_START_S", "250.0"))
EARLY_SINGLE_HIT_FLOOR = float(os.environ.get("EARLY_SINGLE_HIT_FLOOR", "0.0"))
EARLY_SINGLE_HIT_HORIZON_S = float(os.environ.get("EARLY_SINGLE_HIT_HORIZON_S", "50.0"))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


raw = load_module("legacy_raw_feature_pipeline", LEGACY / "raw_feature_pipeline.py")
rep = load_module("legacy_repeated_seed_eval", LEGACY / "repeated_seed_eval.py")


def configure_legacy_modules() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    raw.ROOT = ROOT
    raw.OUT = OUT
    raw.WORK = WORK
    raw.SOURCE_5 = SOURCE_5
    raw.TARGET_100 = TARGET_100
    raw.PUBLIC = PUBLIC_ROOT
    raw.ONSET_OVERRIDE_CSV = WORK / "onset_times.csv"

    rep.ROOT = ROOT
    rep.OUT = OUT
    rep.WORK = WORK
    rep.SEED_COUNT = N_SEEDS
    rep.SPLIT_POLICY = "constrained"
    rep.HORIZONS_CONFIRM = (100.0, 150.0)
    rep.HORIZONS_CASCADE = HORIZONS
    rep.USE_PREFIX_GLOBAL_SHAPE = True
    rep.INCLUDE_ABSOLUTE_VOLTAGE = False
    rep.PREFIX_CACHE_TAG = "phrc_tags_2026_global"


def select_public_voltage_trace(g: pd.DataFrame) -> tuple[np.ndarray, str]:
    priority = [
        "hioki_u1_5_voltage_v",
        "battery_voltage_1_v",
        "total_voltage_1_v",
        "total_voltage_2_v",
    ]
    for col in priority:
        if col in g.columns:
            v = pd.to_numeric(g[col], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(v).mean() > 0.60 and np.nanmedian(np.abs(v)) > 0.5:
                return v, col

    single_cols = [
        c
        for c in g.columns
        if re.fullmatch(r"single_voltage_\d+_v", str(c)) and pd.to_numeric(g[c], errors="coerce").notna().mean() > 0.60
    ]
    if single_cols:
        single = g[single_cols].apply(pd.to_numeric, errors="coerce")
        trace = single.median(axis=1, skipna=True).to_numpy(dtype=float)
        finite = trace[np.isfinite(trace)]
        if len(finite):
            baseline = float(np.nanmedian(finite[: min(len(finite), 30)]))
            # Some public module/pack files store cell-voltage deviations near zero.
            # Shift to a nominal LFP voltage so the existing scale-normalized features remain numerically stable.
            return trace - baseline + 3.2, "median_single_voltage_shape_shifted"
    raise ValueError("no usable voltage-only trace")


def load_public_current_samples() -> list[Any]:
    combined = PUBLIC_ROOT / "model_ready_1s" / "combined_all_1s.csv"
    if not combined.exists():
        return []
    df = pd.read_csv(combined, low_memory=False)
    samples: list[Any] = []
    skipped: list[dict[str, Any]] = []
    for source_id, g in df.groupby("source_file_id", sort=True):
        try:
            time = pd.to_numeric(g["time_s"], errors="coerce")
            voltage, voltage_source = select_public_voltage_trace(g)
            t, v = raw.robust_series(time, pd.Series(voltage))
            if len(t) < 20:
                skipped.append({"source_file_id": source_id, "reason": "short_after_cleaning"})
                continue
            onset_s, onset_source = raw.estimate_onset(t, v, 1)
            meta = g.iloc[0].to_dict()
            sample = raw.Sample(
                sample_id=raw.safe_slug(f"public__{source_id}"),
                path=str(combined),
                domain="public",
                file_name=f"{source_id}.csv",
                source_group=str(meta.get("system_level", "public")),
                binary=1,
                severity_name=None,
                severity_ord=None,
                hard_negative=0,
                time=t,
                voltage=v,
                point_label=None,
                onset_s=onset_s,
                onset_source=f"{onset_source};{voltage_source}",
                system_level=str(meta.get("system_level", "")),
            )
            samples.append(sample)
        except Exception as exc:
            skipped.append({"source_file_id": source_id, "reason": str(exc)})
    pd.DataFrame(skipped).to_csv(OUT / "public_skipped_voltage_traces.csv", index=False, encoding="utf-8-sig")
    return samples


def build_raw_features() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    window_path = WORK / "window_features.csv"
    public_window_path = WORK / "public_window_features.csv"
    inventory_path = OUT / "raw_data_inventory.csv"
    if not FORCE_REBUILD and window_path.exists() and public_window_path.exists() and inventory_path.exists():
        return pd.read_csv(window_path, low_memory=False), pd.read_csv(public_window_path, low_memory=False), pd.read_csv(inventory_path)

    print("loading source/target raw xlsx files", flush=True)
    samples = raw.load_source_target_samples()
    onset_info = raw.apply_onset_overrides(samples)
    public_samples = load_public_current_samples()

    inventory = pd.DataFrame(
        [
            {
                "sample_id": s.sample_id,
                "domain": s.domain,
                "file_name": s.file_name,
                "path": s.path,
                "binary": s.binary,
                "severity_name": s.severity_name,
                "hard_negative": s.hard_negative,
                "n_points": len(s.time),
                "duration_s": float(s.time[-1] - s.time[0]) if len(s.time) else np.nan,
                "onset_s": s.onset_s,
                "onset_source": s.onset_source,
                "system_level": getattr(s, "system_level", None),
            }
            for s in [*samples, *public_samples]
        ]
    )
    inventory["onset_override_used"] = onset_info.get("used", 0)
    inventory.to_csv(inventory_path, index=False, encoding="utf-8-sig")

    print(f"making source/target windows: {len(samples)} files", flush=True)
    win_parts = []
    for i, sample in enumerate(samples, start=1):
        part = raw.make_window_features(sample)
        if len(part):
            win_parts.append(part)
        if i % 50 == 0:
            print(f"windowed source/target {i}/{len(samples)}", flush=True)
    window_df = pd.concat(win_parts, ignore_index=True)
    window_df.to_csv(window_path, index=False, encoding="utf-8-sig")

    print(f"making public windows: {len(public_samples)} files", flush=True)
    pub_parts = []
    for sample in public_samples:
        part = raw.make_window_features(sample)
        if len(part):
            pub_parts.append(part)
    public_windows = pd.concat(pub_parts, ignore_index=True) if pub_parts else pd.DataFrame()
    public_windows.to_csv(public_window_path, index=False, encoding="utf-8-sig")
    return window_df, public_windows, inventory


def duplicate_groups(window_df: pd.DataFrame) -> pd.DataFrame:
    target_meta = (
        window_df[window_df["domain"] == "target100"][
            ["sample_id", "file_name", "binary_file", "hard_negative_file", "severity_name"]
        ]
        .drop_duplicates("sample_id")
        .rename(columns={"binary_file": "binary", "hard_negative_file": "hard_negative"})
    )
    target_meta["duplicate_group"] = [
        rep.duplicate_group_name(file_name, binary)
        for file_name, binary in zip(target_meta["file_name"], target_meta["binary"])
    ]
    return target_meta


def merge_horizon_predictions(bundles: list[dict[str, Any]], tables: dict[float, pd.DataFrame], ids: list[str]) -> pd.DataFrame:
    parts = [rep.predict_horizon(bundle, tables[bundle["horizon"]], ids) for bundle in bundles]
    base = parts[0]
    for part in parts[1:]:
        prob_cols = [c for c in part.columns if c.startswith("prob_")]
        base = base.merge(part[["sample_id", *prob_cols]], on="sample_id", how="left")
    return base


def select_thresholds_for_objective(val_pred: pd.DataFrame, horizons: tuple[float, ...], objective: str) -> dict[float, float]:
    candidates: dict[float, np.ndarray] = {}
    for horizon in horizons:
        prob = val_pred[f"prob_{int(horizon)}s"].to_numpy(dtype=float)
        prob = prob[np.isfinite(prob)]
        if len(prob) == 0:
            candidates[horizon] = np.array([0.75], dtype=float)
            continue
        if objective == "specificity_guard":
            base = np.array([0.66, 0.74, 0.82, 0.90, 0.95], dtype=float)
            qs = np.quantile(prob, [0.50, 0.65, 0.78, 0.88])
        else:
            base = np.array([0.55, 0.66, 0.76, 0.86, 0.93], dtype=float)
            qs = np.quantile(prob, [0.35, 0.55, 0.72, 0.86])
        vals = np.unique(np.clip(np.concatenate([base, qs]), 0.02, 0.995))
        if len(vals) > 3:
            vals = np.unique(np.quantile(vals, np.linspace(0, 1, 3)))
        candidates[horizon] = vals

    best: tuple[float, dict[float, float]] | None = None
    for combo in product(*(candidates[h] for h in horizons)):
        thresholds = {h: float(t) for h, t in zip(horizons, combo)}
        scored_thresholds = apply_decision_margins(thresholds)
        _, metrics = combine_predictions_with_guards(val_pred, scored_thresholds, objective)
        delay_penalty = 0.0 if not np.isfinite(metrics["median_delay_s"]) else min(metrics["median_delay_s"] / 900.0, 0.50)
        if objective == "specificity_guard":
            spec_gap = max(0.0, SPEC_TARGET - float(metrics["specificity"]))
            acc_gap = max(0.0, ACC_TARGET - float(metrics["accuracy"]))
            rec_gap = max(0.0, RECALL_FLOOR - float(metrics["recall"]))
            score = (
                1.35 * float(metrics["accuracy"])
                + 1.10 * float(metrics["f1"])
                + 1.05 * float(metrics["specificity"])
                + 0.35 * float(metrics["recall"])
                - 3.2 * spec_gap
                - 1.2 * acc_gap
                - 1.0 * rec_gap
                - 0.09 * float(metrics["fp"])
                - delay_penalty
            )
        else:
            score = (
                1.35 * float(metrics["accuracy"])
                + 1.20 * float(metrics["f1"])
                + 0.45 * float(metrics["specificity"])
                + 0.55 * float(metrics["recall"])
                - 0.07 * float(metrics["fp"])
                - 0.70 * delay_penalty
            )
        if best is None or score > best[0]:
            best = (float(score), thresholds)
    assert best is not None
    return best[1]


def apply_decision_margins(thresholds: dict[float, float]) -> dict[float, float]:
    """Apply pre-specified conservative margins to late horizons.

    Long voltage-only prefixes are more exposed to slow normal drift than short
    prefixes. A small late-horizon guard suppresses borderline late alarms while
    leaving early high-confidence short-circuit evidence unchanged.
    """
    if LATE_HORIZON_MARGIN <= 0:
        return dict(thresholds)
    adjusted = dict(thresholds)
    for horizon in adjusted:
        if float(horizon) >= LATE_HORIZON_START_S:
            adjusted[horizon] = float(min(0.999999, adjusted[horizon] + LATE_HORIZON_MARGIN))
    return adjusted


def combine_predictions_with_guards(base: pd.DataFrame, thresholds: dict[float, float], mode: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    out = base.copy()
    out["y_true"] = out["binary"].astype(int)
    sorted_horizons = sorted(float(h) for h in thresholds)
    hit_matrix = []
    for horizon in sorted_horizons:
        col = f"prob_{int(horizon)}s"
        hit_matrix.append(out[col].to_numpy(dtype=float) >= float(thresholds[horizon]))
    hits = np.vstack(hit_matrix).T if hit_matrix else np.zeros((len(out), 0), dtype=bool)

    if EARLY_SINGLE_HIT_FLOOR > 0 and EARLY_SINGLE_HIT_HORIZON_S in sorted_horizons and hits.size:
        early_idx = sorted_horizons.index(EARLY_SINGLE_HIT_HORIZON_S)
        early_prob = out[f"prob_{int(EARLY_SINGLE_HIT_HORIZON_S)}s"].to_numpy(dtype=float)
        only_early = hits[:, early_idx] & (hits.sum(axis=1) == 1)
        weak_single_early = only_early & (early_prob < EARLY_SINGLE_HIT_FLOOR)
        hits[weak_single_early, early_idx] = False

    pred = hits.any(axis=1) if hits.size else np.zeros(len(out), dtype=bool)
    first_idx = np.argmax(hits, axis=1) if hits.size else np.zeros(len(out), dtype=int)
    horizon_arr = np.asarray(sorted_horizons, dtype=float)
    alarm = horizon_arr[first_idx] if hits.size else np.full(len(out), np.nan)
    alarm = alarm.astype(float)
    alarm[~pred] = np.nan
    out["y_pred"] = pred.astype(int)
    out["alarm_time_s"] = alarm
    out["delay_s"] = np.where(
        (out["y_true"] == 1) & (out["y_pred"] == 1) & np.isfinite(out["onset_s"]),
        np.maximum(0.0, out["alarm_time_s"] - out["onset_s"]),
        np.nan,
    )
    metrics = rep.metric_row(out["y_true"].to_numpy(dtype=int), out["y_pred"].to_numpy(dtype=int), out["delay_s"].to_numpy(dtype=float))
    metrics["model"] = mode
    metrics["thresholds"] = ";".join(f"{int(h)}s:{thresholds[h]:.6g}" for h in sorted_horizons)
    hard_norm = out[(out["y_true"] == 0) & (out["hard_negative"] == 1)]
    metrics["hard_negative_fpr"] = float(hard_norm["y_pred"].mean()) if len(hard_norm) else 0.0
    mild = out[(out["y_true"] == 1) & (out["severity_name"].astype(str).str.contains("10ohm|1ohm", case=False, na=False))]
    metrics["mild_recall"] = float(mild["y_pred"].mean()) if len(mild) else np.nan
    return out, metrics


def summarize_metrics(metrics: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    metric_cols = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "specificity",
        "false_alarm_rate",
        "miss_rate",
        "hard_negative_fpr",
        "mild_recall",
        "mean_delay_s",
        "median_delay_s",
        "p95_delay_s",
        "fp",
        "fn",
    ]
    rows = []
    for key, g in metrics.groupby(group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = {col: val for col, val in zip(group_cols, key)}
        row["n_seeds"] = int(g["seed"].nunique()) if "seed" in g.columns else int(len(g))
        for col in metric_cols:
            if col in g.columns:
                row[f"{col}_mean"] = float(g[col].mean())
                row[f"{col}_std"] = float(g[col].std(ddof=1)) if len(g[col].dropna()) > 1 else 0.0
                row[f"{col}_min"] = float(g[col].min())
                row[f"{col}_max"] = float(g[col].max())
        rows.append(row)
    return pd.DataFrame(rows)


def run_regime_eval(window_df: pd.DataFrame, public_windows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    window_df = rep.add_residual_compactness_features(window_df)
    feature_cols = rep.build_feature_columns(window_df)
    (OUT / "feature_columns_2026.json").write_text(json.dumps(feature_cols, ensure_ascii=False, indent=2), encoding="utf-8")

    target_meta = duplicate_groups(window_df)
    eval_seeds, split_diag = rep.select_eval_seeds(target_meta, N_SEEDS)
    split_diag.to_csv(OUT / "split_diagnostics_30seed.csv", index=False, encoding="utf-8-sig")
    print(f"accepted seeds: {eval_seeds}", flush=True)

    window_df["duplicate_group"] = [
        rep.duplicate_group_name(file_name, binary) if domain == "target100" else sample_id
        for file_name, binary, domain, sample_id in zip(
            window_df["file_name"], window_df["binary_file"], window_df["domain"], window_df["sample_id"]
        )
    ]
    source_ids = set(window_df.loc[window_df["domain"] == "source5", "sample_id"].drop_duplicates())
    prefix_tables = rep.load_or_build_prefix_tables(window_df, feature_cols, HORIZONS)

    public_prefix_tables: dict[float, pd.DataFrame] = {}
    public_ids: list[str] = []
    if len(public_windows):
        public_windows = rep.add_residual_compactness_features(public_windows)
        public_windows["duplicate_group"] = public_windows["sample_id"]
        public_ids = list(public_windows["sample_id"].drop_duplicates())
        for horizon in HORIZONS:
            public_prefix_tables[horizon] = rep.aggregate_prefix_features(public_windows, feature_cols, horizon)

    regimes = [
        {
            "regime": "SourceOnly_5AhBase_LR",
            "head": "lr",
            "train": "source",
            "source_weight": 1.0,
            "hard_weight": 1.0,
            "proto": False,
        },
        {
            "regime": "TargetOnly_100Ah_LR",
            "head": "lr",
            "train": "target",
            "source_weight": 1.0,
            "hard_weight": 1.0,
            "proto": False,
        },
        {
            "regime": "PHRC_TAGS_2026_LR_balanced",
            "head": "lr",
            "train": "pool",
            "source_weight": 1.20,
            "hard_weight": 2.25,
            "proto": True,
            "objective": "balanced",
        },
        {
            "regime": "PHRC_TAGS_2026_LR_spec93",
            "head": "lr",
            "train": "pool",
            "source_weight": 1.20,
            "hard_weight": 3.00,
            "proto": True,
            "objective": "specificity_guard",
        },
    ]
    if REGIME_SET in {"full", "all"}:
        regimes.extend(
            [
                {
                    "regime": "NaivePool_5Ah100Ah_HGB",
                    "head": "hgb",
                    "train": "pool",
                    "source_weight": 1.0,
                    "hard_weight": 1.0,
                    "proto": False,
                    "objective": "balanced",
                },
                {
                    "regime": "PHRC_no_prototype_HGB",
                    "head": "hgb",
                    "train": "pool",
                    "source_weight": 1.20,
                    "hard_weight": 3.00,
                    "proto": False,
                    "objective": "specificity_guard",
                },
                {
                    "regime": "PHRC_no_hardnegative_HGB",
                    "head": "hgb",
                    "train": "pool",
                    "source_weight": 1.20,
                    "hard_weight": 1.0,
                    "proto": True,
                    "objective": "specificity_guard",
                },
            ]
        )
    if REGIME_SET in {"et", "full_et", "all"}:
        regimes.extend(
            [
                {
                    "regime": "PHRC_TAGS_2026_ET_spec93",
                    "head": "et",
                    "train": "pool",
                    "source_weight": 1.25,
                    "hard_weight": 3.00,
                    "proto": True,
                    "objective": "specificity_guard",
                },
            ]
        )
    if REGIME_SET == "et_only":
        regimes = [
            {
                "regime": "PHRC_TAGS_2026_ET_spec93",
                "head": "et",
                "train": "pool",
                "source_weight": 1.25,
                "hard_weight": 3.00,
                "proto": True,
                "objective": "specificity_guard",
            }
        ]
    elif REGIME_SET == "hgb_only":
        regimes = [
            {
                "regime": "PHRC_TAGS_2026_HGB_spec93",
                "head": "hgb",
                "train": "pool",
                "source_weight": 1.20,
                "hard_weight": 3.00,
                "proto": True,
                "objective": "specificity_guard",
            }
        ]

    (OUT / "regime_protocol.json").write_text(json.dumps(regimes, ensure_ascii=False, indent=2), encoding="utf-8")

    rows: list[dict[str, Any]] = []
    pred_parts: list[pd.DataFrame] = []
    public_rows: list[dict[str, Any]] = []
    public_pred_parts: list[pd.DataFrame] = []
    for regime in regimes:
        rep.HEAD_MODEL = regime["head"]
        rep.SOURCE_WEIGHT = float(regime["source_weight"])
        rep.HARD_NEG_WEIGHT = float(regime["hard_weight"])
        rep.NORMAL_WEIGHT = float(regime.get("normal_weight", 1.0))
        rep.TARGET_NORMAL_WEIGHT = float(regime.get("target_normal_weight", 1.0))
        rep.USE_PROTOTYPE_FEATURES = bool(regime["proto"])
        print(f"running regime {regime['regime']}", flush=True)
        for seed in eval_seeds:
            split = rep.stratified_target_split(target_meta, seed)
            if regime["train"] == "source":
                train_ids = set(source_ids)
            elif regime["train"] == "target":
                train_ids = set(split["train"])
            else:
                train_ids = set(source_ids) | set(split["train"])

            bundles = [rep.train_horizon_model(prefix_tables[horizon], train_ids, horizon, seed) for horizon in HORIZONS]
            val_pred = merge_horizon_predictions(bundles, prefix_tables, split["val"])
            objective = str(regime.get("objective", "balanced"))
            base_thresholds = select_thresholds_for_objective(val_pred, HORIZONS, objective)
            thresholds = apply_decision_margins(base_thresholds)

            for split_name in ["val", "test"]:
                ids = split[split_name]
                base = merge_horizon_predictions(bundles, prefix_tables, ids)
                pred, metrics = combine_predictions_with_guards(base, thresholds, regime["regime"])
                metrics.update(
                    {
                        **regime,
                        "seed": seed,
                        "split": split_name,
                        "base_thresholds_json": json.dumps(base_thresholds),
                        "thresholds_json": json.dumps(thresholds),
                        "late_horizon_margin": LATE_HORIZON_MARGIN,
                        "late_horizon_start_s": LATE_HORIZON_START_S,
                        "early_single_hit_floor": EARLY_SINGLE_HIT_FLOOR,
                        "early_single_hit_horizon_s": EARLY_SINGLE_HIT_HORIZON_S,
                    }
                )
                rows.append(metrics)
                pred["regime"] = regime["regime"]
                pred["seed"] = seed
                pred["split"] = split_name
                pred["base_thresholds_json"] = json.dumps(base_thresholds)
                pred["thresholds_json"] = json.dumps(thresholds)
                pred["late_horizon_margin"] = LATE_HORIZON_MARGIN
                pred["late_horizon_start_s"] = LATE_HORIZON_START_S
                pred["early_single_hit_floor"] = EARLY_SINGLE_HIT_FLOOR
                pred["early_single_hit_horizon_s"] = EARLY_SINGLE_HIT_HORIZON_S
                pred_parts.append(pred)

            if public_ids:
                public_base = merge_horizon_predictions(bundles, public_prefix_tables, public_ids)
                public_pred, public_metrics = combine_predictions_with_guards(public_base, thresholds, regime["regime"])
                public_metrics.update(
                    {
                        **regime,
                        "seed": seed,
                        "split": "public_positive",
                        "base_thresholds_json": json.dumps(base_thresholds),
                        "thresholds_json": json.dumps(thresholds),
                        "late_horizon_margin": LATE_HORIZON_MARGIN,
                        "late_horizon_start_s": LATE_HORIZON_START_S,
                        "early_single_hit_floor": EARLY_SINGLE_HIT_FLOOR,
                        "early_single_hit_horizon_s": EARLY_SINGLE_HIT_HORIZON_S,
                    }
                )
                public_rows.append(public_metrics)
                public_pred["regime"] = regime["regime"]
                public_pred["seed"] = seed
                public_pred["split"] = "public_positive"
                public_pred["base_thresholds_json"] = json.dumps(base_thresholds)
                public_pred["thresholds_json"] = json.dumps(thresholds)
                public_pred["late_horizon_margin"] = LATE_HORIZON_MARGIN
                public_pred["late_horizon_start_s"] = LATE_HORIZON_START_S
                public_pred["early_single_hit_floor"] = EARLY_SINGLE_HIT_FLOOR
                public_pred["early_single_hit_horizon_s"] = EARLY_SINGLE_HIT_HORIZON_S
                public_pred_parts.append(public_pred)
        print(f"finished regime {regime['regime']}", flush=True)
        if rows:
            pd.DataFrame(rows).to_csv(OUT / "full_retrain_30seed_metrics_partial.csv", index=False, encoding="utf-8-sig")
        if pred_parts:
            pd.concat(pred_parts, ignore_index=True).to_csv(
                OUT / "full_retrain_30seed_predictions_partial.csv", index=False, encoding="utf-8-sig"
            )
        if public_rows:
            pd.DataFrame(public_rows).to_csv(OUT / "public_positive_30seed_metrics_partial.csv", index=False, encoding="utf-8-sig")

    metrics = pd.DataFrame(rows)
    predictions = pd.concat(pred_parts, ignore_index=True)
    public_metrics = pd.DataFrame(public_rows)
    public_predictions = pd.concat(public_pred_parts, ignore_index=True) if public_pred_parts else pd.DataFrame()

    metrics.to_csv(OUT / "full_retrain_30seed_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(OUT / "full_retrain_30seed_predictions.csv", index=False, encoding="utf-8-sig")
    public_metrics.to_csv(OUT / "public_positive_30seed_metrics.csv", index=False, encoding="utf-8-sig")
    public_predictions.to_csv(OUT / "public_positive_30seed_predictions.csv", index=False, encoding="utf-8-sig")

    target_summary = summarize_metrics(metrics[metrics["split"] == "test"].copy(), ["regime"])
    target_summary = target_summary.sort_values(["f1_mean", "accuracy_mean"], ascending=False)
    target_summary.to_csv(OUT / "full_retrain_30seed_summary.csv", index=False, encoding="utf-8-sig")

    if len(public_metrics):
        public_summary = summarize_metrics(public_metrics, ["regime"])
        public_summary = public_summary.sort_values(["recall_mean", "median_delay_s_mean"], ascending=[False, True])
    else:
        public_summary = pd.DataFrame()
    public_summary.to_csv(OUT / "public_positive_30seed_summary.csv", index=False, encoding="utf-8-sig")
    return target_summary, public_summary, predictions


def write_run_report(target_summary: pd.DataFrame, public_summary: pd.DataFrame, inventory: pd.DataFrame) -> None:
    def table_text(df: pd.DataFrame) -> str:
        return df.to_csv(index=False)

    inventory_summary = (
        inventory.groupby(["domain", "binary"], dropna=False)["sample_id"]
        .count()
        .rename("n_files")
        .reset_index()
    )
    lines = [
        "# Full raw-data retraining report: PHRC-TAGS 2026",
        "",
        "## What was rerun",
        "",
        "- Source domain: raw 5Ah xlsx files.",
        "- Target domain: raw 100Ah xlsx files, including copied/difficult normal files.",
        "- Public validation: current cleaned public 1s CSV files; positive-only, so public specificity is not estimable.",
        "- No previous prediction/result table is used as model input.",
        f"- Late-horizon voltage-drift guard: thresholds at >= {LATE_HORIZON_START_S:.0f} s are increased by {LATE_HORIZON_MARGIN:.6f}.",
        f"- Single early-hit guard: a lone {EARLY_SINGLE_HIT_HORIZON_S:.0f} s alarm requires probability >= {EARLY_SINGLE_HIT_FLOOR:.6f}.",
        "",
        "## Method type",
        "",
        "- This is not a deep-learning model. It is a voltage-only feature-engineered transfer ensemble with prototype/hard-negative calibration and sequential file-level consensus.",
        "- File-level consensus means multi-horizon prefix predictions are aggregated into one test-file decision and alarm time; it does not mean loading old results.",
        "",
        "## Raw data inventory",
        "",
        "```csv",
        table_text(inventory_summary).strip(),
        "```",
        "",
        "## 30-seed 100Ah target-test summary",
        "",
        "```csv",
        table_text(target_summary).strip(),
        "```",
        "",
        "## 30-seed public positive-only summary",
        "",
        "```csv",
        table_text(public_summary).strip() if len(public_summary) else "No public windows were available.",
        "```",
        "",
        "## Innovation statement",
        "",
        "PHRC-TAGS 2026 is positioned as a pure-voltage, capacity-transfer detector: a 5Ah source-domain base is reused on 100Ah cells through capacity-invariant prefix-shape features, target hard-negative calibration, prototype-distance margins, and validation-selected early multi-horizon consensus.",
    ]
    (OUT / "full_retrain_2026_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    configure_legacy_modules()
    window_df, public_windows, inventory = build_raw_features()
    target_summary, public_summary, _ = run_regime_eval(window_df, public_windows)
    write_run_report(target_summary, public_summary, inventory)
    print("target summary")
    print(target_summary.to_string(index=False))
    print("public summary")
    print(public_summary.to_string(index=False) if len(public_summary) else "No public summary")
    print(f"outputs written to {OUT}")


if __name__ == "__main__":
    main()
