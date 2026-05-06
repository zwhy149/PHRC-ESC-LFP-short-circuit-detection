import json
import math
import os
import re
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

warnings.filterwarnings("ignore")
torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results"
FIGURES = ROOT / "figures"
REPORTS = ROOT / "docs"
SOURCE_ROOT = Path(os.environ.get("PHRC_ESC_5AH_ROOT", ROOT / "data" / "5Ah"))
TARGET_ROOT = Path(os.environ.get("PHRC_ESC_100AH_ROOT", ROOT / "data" / "100Ah"))

SEED = 20260428
FOLDS = 5
TARGET_COPIES = 5
SEQ_LEN = 128
EPOCHS = 8
BATCH = 32
CLASS_NAMES = ["Normal", "10ohm", "1ohm", "0.1ohm", "0.01ohm"]
CLASS_LABELS = ["Normal", "10 Ω", "1 Ω", "0.1 Ω", "0.01 Ω"]
COLORS = ["#4C78A8", "#009E73", "#F2B701", "#D55E00", "#CC79A7"]

np.random.seed(SEED)
torch.manual_seed(SEED)
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)


def safe_name(path):
    return Path(path).name


def pct(x):
    return f"{100 * float(x):.2f}%"


def infer_source_type(family):
    return "Synthetic/Augmented" if "|aug|" in str(family) else "Real/Raw"


def load_feature_tables():
    src = pd.read_csv(TABLES / "features_5Ah.csv")
    tgt = pd.read_csv(TABLES / "features_100Ah.csv")
    src["domain"] = "5Ah"
    tgt["domain"] = "100Ah"
    df = pd.concat([src, tgt], ignore_index=True)
    meta = ["file", "domain", "protocol", "class", "class_id", "binary_label", "family"]
    features = [c for c in df.columns if c not in meta]
    for c in features:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    df["class_id"] = pd.to_numeric(df["class_id"]).astype(int)
    df["binary_label"] = pd.to_numeric(df["binary_label"]).astype(int)
    return df, features


def feature_sets(features):
    basic = {
        "duration", "log_n", "dt", "v_mean", "v_std", "v_iqr", "v_range", "v_p90_p10",
        "v_start", "v_end", "v_min", "v_max", "head_mean", "tail_mean", "head_tail_shift",
        "head_tail_ratio", "global_slope", "global_r2", "seg_slope", "seg_range",
        "seg_drop_count", "dv_min", "dv_max", "dv_std", "dv_iqr", "dv_abs_p95",
        "d2_min", "d2_max", "d2_std", "max_step", "autocorr1",
        "protocol_charge", "protocol_gz", "protocol_dt", "protocol_unknown", "domain_100Ah",
    }
    physics = {
        "event_time_frac", "min_time_frac", "drop_detrended", "drop_raw", "drop_ratio",
        "raw_drop_ratio", "area_drop", "area_drop_norm", "recovery_ratio", "event_min_dv",
        "event_z_neg", "post_min_slope", "residual_energy", "short_score",
    }
    is_shape = lambda c: c.startswith("shapelet_") or c.startswith("paa_")
    is_wave = lambda c: c.startswith("wp_resid_") or c.startswith("haar_")
    m0 = [c for c in features if c in basic]
    m1 = [c for c in features if c in basic or c in physics]
    m2 = [c for c in features if c in basic or c in physics or is_shape(c)]
    m3 = [c for c in features if c in basic or c in physics or is_shape(c) or is_wave(c) or c.startswith("relax_")]
    return {"M0": m0, "M1": m1, "M2": m2, "M3": m3}


def make_folds(y):
    skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    return list(skf.split(np.zeros(len(y)), y))


def repeat_target_train(src_idx, tgt_train_idx, n_src):
    src = np.array(src_idx, dtype=int)
    tgt = np.array(tgt_train_idx, dtype=int) + n_src
    return np.concatenate([src] + [tgt for _ in range(TARGET_COPIES)])


def metric_bundle(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    fprs, fnrs = [], []
    for i, _ in enumerate(labels):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        fprs.append(fp / max(1, fp + tn))
        fnrs.append(fn / max(1, fn + tp))
    return {
        "n": int(len(y_true)),
        "accuracy": float(acc),
        "macro_f1": float(f1),
        "macro_fpr": float(np.mean(fprs)),
        "macro_fnr": float(np.mean(fnrs)),
        "cm": cm,
    }


def clf_pipeline(model, k=56):
    return Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif, k=k)),
        ("model", model),
    ])


def build_feature_model(name, labels):
    if name == "RF":
        return clf_pipeline(RandomForestClassifier(n_estimators=160, max_depth=None, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1))
    if name == "Linear-SVM":
        return clf_pipeline(CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=SEED, dual="auto", max_iter=8000), cv=3))
    if name == "RBF-SVM":
        return clf_pipeline(SVC(kernel="rbf", C=5.0, gamma="scale", probability=True, class_weight="balanced", random_state=SEED))
    if name == "Proposed PHRC-ESC":
        rf = RandomForestClassifier(n_estimators=180, class_weight="balanced_subsample", random_state=SEED, n_jobs=-1)
        et = ExtraTreesClassifier(n_estimators=160, class_weight="balanced", random_state=SEED + 1, n_jobs=-1)
        knn = KNeighborsClassifier(n_neighbors=5, weights="distance")
        vote = VotingClassifier([("rf", rf), ("et", et), ("knn", knn)], voting="soft", weights=[2, 2, 1])
        return clf_pipeline(vote, k=64)
    raise ValueError(name)


def predict_proba_safe(model, X, classes):
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        model_classes = list(model.classes_)
    else:
        decision = model.decision_function(X)
        if decision.ndim == 1:
            decision = np.vstack([-decision, decision]).T
        decision = decision - decision.max(axis=1, keepdims=True)
        proba = np.exp(decision)
        proba /= proba.sum(axis=1, keepdims=True)
        model_classes = list(model.classes_)
    out = np.zeros((len(X), len(classes)))
    for j, c in enumerate(classes):
        if c in model_classes:
            out[:, j] = proba[:, model_classes.index(c)]
    denom = out.sum(axis=1, keepdims=True)
    denom[denom == 0] = 1.0
    return out / denom


def calibrator_features(row, base_probs):
    return np.array([
        base_probs[0] if len(base_probs) > 0 else 0,
        base_probs[3] if len(base_probs) > 3 else 0,
        (base_probs[3] if len(base_probs) > 3 else 0) - (base_probs[0] if len(base_probs) > 0 else 0),
        row.get("shapelet_best_drop", 0.0),
        row.get("drop_detrended", 0.0),
        row.get("relax_resid_range", 0.0),
        row.get("shapelet_best_concentration", 0.0),
        row.get("shapelet_best_recovery", 0.0),
        row.get("event_z_neg", 0.0),
        row.get("paa_v_23", 0.0),
        row.get("v_range", 0.0),
    ], dtype=np.float32)


def fit_hard_boundary_calibrator(df_train, base_model, features, classes):
    sub = df_train[df_train["class_id"].isin([0, 3])].copy()
    if sub["class_id"].nunique() < 2:
        return None
    Xbase = sub[features].to_numpy(dtype=np.float32)
    probs = predict_proba_safe(base_model, Xbase, classes)
    Xc = np.vstack([calibrator_features(row, probs[i]) for i, (_, row) in enumerate(sub.iterrows())])
    yc = (sub["class_id"].to_numpy() == 3).astype(int)
    clf = Pipeline([
        ("scale", StandardScaler()),
        ("lr", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED)),
    ])
    clf.fit(Xc, yc)
    scores = clf.predict_proba(Xc)[:, 1]
    best_th, best_score = 0.5, -1
    for th in np.unique(np.r_[scores, 0.5]):
        pred = (scores >= th).astype(int)
        tp = ((yc == 1) & (pred == 1)).sum()
        tn = ((yc == 0) & (pred == 0)).sum()
        fp = ((yc == 0) & (pred == 1)).sum()
        fn = ((yc == 1) & (pred == 0)).sum()
        score = 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp)) - 0.01 * fp
        if score > best_score:
            best_score, best_th = score, float(th)
    return clf, best_th


def apply_hard_boundary(df_test, base_model, features, classes, probs, pred, calibrator):
    if calibrator is None or 3 not in classes:
        return probs, pred, ["" for _ in pred]
    clf, th = calibrator
    calibrated = ["" for _ in pred]
    for i, (_, row) in enumerate(df_test.iterrows()):
        if pred[i] != 0:
            continue
        xc = calibrator_features(row, probs[i]).reshape(1, -1)
        p = clf.predict_proba(xc)[0, 1]
        if p >= th:
            j3 = classes.index(3)
            j0 = classes.index(0)
            probs[i, j3] = max(probs[i, j3], p)
            probs[i, j0] = min(probs[i, j0], 1 - p)
            probs[i] = probs[i] / max(1e-12, probs[i].sum())
            pred[i] = 3
            calibrated[i] = "learned_normal_0p1_boundary"
    return probs, pred, calibrated


def evaluate_feature_model(df_src, df_tgt, features, task, model_name, use_calibrator=False):
    label_col = "binary_label" if task == "binary" else "class_id"
    classes = [0, 1] if task == "binary" else [0, 1, 2, 3, 4]
    folds = make_folds(df_tgt[label_col].to_numpy())
    combined = pd.concat([df_src, df_tgt], ignore_index=True)
    src_idx = np.arange(len(df_src))
    records, fold_rows = [], []
    for fold, (tr_tgt, te_tgt) in enumerate(folds, 1):
        train_idx = repeat_target_train(src_idx, tr_tgt, len(df_src))
        test_idx = te_tgt + len(df_src)
        df_train = combined.iloc[train_idx].copy()
        df_tgt_train = df_tgt.iloc[tr_tgt].copy()
        df_test = combined.iloc[test_idx].copy()
        model = build_feature_model(model_name, classes)
        Xtr = df_train[features].to_numpy(dtype=np.float32)
        ytr = df_train[label_col].to_numpy()
        t0 = time.perf_counter()
        model.fit(Xtr, ytr)
        fit_s = time.perf_counter() - t0
        calibrator = None
        if use_calibrator and task == "severity":
            calibrator = fit_hard_boundary_calibrator(df_tgt_train, model, features, classes)
        Xte = df_test[features].to_numpy(dtype=np.float32)
        t1 = time.perf_counter()
        probs = predict_proba_safe(model, Xte, classes)
        pred = np.array([classes[i] for i in probs.argmax(axis=1)])
        probs, pred, calibrated = apply_hard_boundary(df_test, model, features, classes, probs, pred, calibrator)
        infer_ms = 1000 * (time.perf_counter() - t1) / max(1, len(df_test))
        for i, (_, row) in enumerate(df_test.iterrows()):
            rec = {
                "model": model_name,
                "task": task,
                "fold": fold,
                "file": row["file"],
                "name": safe_name(row["file"]),
                "truth": int(row[label_col]),
                "pred": int(pred[i]),
                "confidence": float(probs[i].max()),
                "score": float(probs[i, classes.index(1)] if 1 in classes else 1 - probs[i, classes.index(0)]),
                "calibrated": calibrated[i],
            }
            for j, c in enumerate(classes):
                rec[f"prob_{c}"] = float(probs[i, j])
            records.append(rec)
        params = getattr(model.named_steps["model"], "n_estimators", np.nan)
        fold_rows.append({"model": model_name, "task": task, "fold": fold, "fit_s": fit_s, "infer_ms_per_sample": infer_ms, "params_proxy": params})
    m = metric_bundle([r["truth"] for r in records], [r["pred"] for r in records], classes)
    return records, fold_rows, m


def read_series(file):
    file = str(file)
    if file.lower().endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)
    cols = list(df.columns)
    lower = [str(c).strip().lower() for c in cols]
    time_candidates = [i for i, c in enumerate(lower) if c in ("time", "t") or "time" in c]
    volt_candidates = [i for i, c in enumerate(lower) if "voltage" in c or c in ("v", "volt")]
    tcol = time_candidates[0] if time_candidates else 0
    vcol = volt_candidates[0] if volt_candidates else (1 if len(cols) > 1 else 0)
    t = pd.to_numeric(df.iloc[:, tcol], errors="coerce").to_numpy(dtype=float)
    v = pd.to_numeric(df.iloc[:, vcol], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(t) & np.isfinite(v)
    t, v = t[mask], v[mask]
    order = np.argsort(t)
    return t[order], v[order]


def resample_sequence(file, seq_len=SEQ_LEN):
    t, v = read_series(file)
    if len(t) < 3:
        return np.zeros((seq_len, 2), dtype=np.float32)
    tq = np.linspace(t[0], t[-1], seq_len)
    vq = np.interp(tq, t, v)
    dv = np.r_[0, np.diff(vq)]
    return np.stack([vq, dv], axis=1).astype(np.float32)


class SeqDataset(torch.utils.data.Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class CNN1D(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 12, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(12, 20, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(20, n_classes)
        )
    def forward(self, x):
        return self.net(x.transpose(1, 2))


class LSTMNet(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.lstm = nn.LSTM(2, 18, batch_first=True)
        self.fc = nn.Linear(18, n_classes)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])


class CNNLSTMNet(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(2, 12, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2))
        self.lstm = nn.LSTM(12, 16, batch_first=True)
        self.fc = nn.Linear(16, n_classes)
    def forward(self, x):
        z = self.conv(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.lstm(z)
        return self.fc(out[:, -1])


class TransformerLite(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.proj = nn.Linear(2, 16)
        enc_layer = nn.TransformerEncoderLayer(d_model=16, nhead=2, dim_feedforward=32, batch_first=True, dropout=0.05)
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.fc = nn.Linear(16, n_classes)
    def forward(self, x):
        z = self.enc(self.proj(x))
        return self.fc(z.mean(dim=1))


def build_torch_model(name, n_classes):
    if name == "1D-CNN":
        return CNN1D(n_classes)
    if name == "LSTM":
        return LSTMNet(n_classes)
    if name == "CNN-LSTM":
        return CNNLSTMNet(n_classes)
    if name == "Light-Transformer":
        return TransformerLite(n_classes)
    raise ValueError(name)


def normalize_sequences(X_train, X_test):
    mean = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)
    std = X_train.reshape(-1, X_train.shape[-1]).std(axis=0)
    std[std == 0] = 1
    return (X_train - mean) / std, (X_test - mean) / std


def evaluate_deep_model(df_src, df_tgt, seq_cache, task, model_name):
    label_col = "binary_label" if task == "binary" else "class_id"
    classes = [0, 1] if task == "binary" else [0, 1, 2, 3, 4]
    folds = make_folds(df_tgt[label_col].to_numpy())
    combined = pd.concat([df_src, df_tgt], ignore_index=True)
    src_idx = np.arange(len(df_src))
    records, fold_rows = [], []
    for fold, (tr_tgt, te_tgt) in enumerate(folds, 1):
        train_idx = repeat_target_train(src_idx, tr_tgt, len(df_src))
        test_idx = te_tgt + len(df_src)
        df_train = combined.iloc[train_idx].copy()
        df_test = combined.iloc[test_idx].copy()
        Xtr = np.stack([seq_cache[f] for f in df_train["file"]])
        Xte = np.stack([seq_cache[f] for f in df_test["file"]])
        Xtr, Xte = normalize_sequences(Xtr, Xte)
        ytr = df_train[label_col].to_numpy(dtype=int)
        yte = df_test[label_col].to_numpy(dtype=int)
        counts = np.bincount(ytr, minlength=len(classes)).astype(float)
        weights = counts.sum() / np.maximum(1, len(classes) * counts)
        model = build_torch_model(model_name, len(classes))
        opt = torch.optim.Adam(model.parameters(), lr=0.0025)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
        loader = torch.utils.data.DataLoader(SeqDataset(Xtr, ytr), batch_size=BATCH, shuffle=True)
        t0 = time.perf_counter()
        model.train()
        for _ in range(EPOCHS):
            for xb, yb in loader:
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
        fit_s = time.perf_counter() - t0
        model.eval()
        t1 = time.perf_counter()
        with torch.no_grad():
            logits = model(torch.tensor(Xte, dtype=torch.float32))
            probs = torch.softmax(logits, dim=1).numpy()
        infer_ms = 1000 * (time.perf_counter() - t1) / max(1, len(Xte))
        pred = probs.argmax(axis=1)
        for i, (_, row) in enumerate(df_test.iterrows()):
            rec = {
                "model": model_name,
                "task": task,
                "fold": fold,
                "file": row["file"],
                "name": safe_name(row["file"]),
                "truth": int(yte[i]),
                "pred": int(pred[i]),
                "confidence": float(probs[i].max()),
                "score": float(probs[i, 1] if len(classes) > 1 else probs[i, 0]),
                "calibrated": "",
            }
            for j, c in enumerate(classes):
                rec[f"prob_{c}"] = float(probs[i, j])
            records.append(rec)
        fold_rows.append({"model": model_name, "task": task, "fold": fold, "fit_s": fit_s, "infer_ms_per_sample": infer_ms, "params_proxy": sum(p.numel() for p in model.parameters())})
    m = metric_bundle([r["truth"] for r in records], [r["pred"] for r in records], classes)
    return records, fold_rows, m


def make_sequence_cache(df):
    cache_file = TABLES / "SCI_v4_sequence_cache.npz"
    files = list(df["file"])
    if cache_file.exists():
        data = np.load(cache_file, allow_pickle=True)
        cached_files = list(data["files"])
        if cached_files == files:
            return {f: data["seqs"][i] for i, f in enumerate(cached_files)}
    seqs = []
    for i, f in enumerate(files, 1):
        if i % 25 == 0:
            print(f"  reading sequence {i}/{len(files)}")
        seqs.append(resample_sequence(f))
    arr = np.stack(seqs)
    np.savez_compressed(cache_file, files=np.array(files, dtype=object), seqs=arr)
    return {f: arr[i] for i, f in enumerate(files)}


def run_sota(df_src, df_tgt, baseline_features, proposed_features):
    all_rows = pd.concat([df_src, df_tgt], ignore_index=True)
    seq_cache = make_sequence_cache(all_rows)
    models = ["RF", "Linear-SVM", "RBF-SVM", "1D-CNN", "LSTM", "CNN-LSTM", "Light-Transformer", "Proposed PHRC-ESC"]
    pred_rows, fold_rows, summary = [], [], []
    for task in ["binary", "severity"]:
        for model in models:
            print(f"SOTA {model} {task}")
            if model in ["1D-CNN", "LSTM", "CNN-LSTM", "Light-Transformer"]:
                rec, folds, met = evaluate_deep_model(df_src, df_tgt, seq_cache, task, model)
            else:
                feats = proposed_features if model == "Proposed PHRC-ESC" else baseline_features
                rec, folds, met = evaluate_feature_model(df_src, df_tgt, feats, task, model, use_calibrator=(model == "Proposed PHRC-ESC" and task == "severity"))
            pred_rows.extend(rec)
            fold_rows.extend(folds)
            summary.append({
                "model": model,
                "task": task,
                "n": met["n"],
                "accuracy": met["accuracy"],
                "macro_f1": met["macro_f1"],
                "macro_fpr": met["macro_fpr"],
                "macro_fnr": met["macro_fnr"],
                "params_proxy": float(np.nanmean([r.get("params_proxy", np.nan) for r in folds])),
                "infer_ms_per_sample": float(np.nanmean([r.get("infer_ms_per_sample", np.nan) for r in folds])),
                "seed": SEED,
                "folds": FOLDS,
                "target_finetune_copies": TARGET_COPIES,
            })
    pd.DataFrame(summary).to_csv(TABLES / "sota_same_data_results.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(TABLES / "sota_same_data_predictions.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(TABLES / "sota_same_data_fold_config.csv", index=False)
    return pd.DataFrame(summary), pd.DataFrame(pred_rows)


def run_ablation(df_src, df_tgt, groups):
    rows, pred_rows = [], []
    variants = [
        ("M0", "Statistical+slope", groups["M0"], False, "statistical, slope, derivative, protocol"),
        ("M1", "M0+physics residual", groups["M1"], False, "adds residual/event/drop features"),
        ("M2", "M1+shapelets", groups["M2"], False, "adds multi-scale shapelet and PAA features"),
        ("M3", "M2+wavelet/Haar", groups["M3"], False, "adds wavelet packet, Haar and relaxation residuals"),
        ("M4", "M3+learned hard boundary", groups["M3"], True, "adds fold-trained Normal-vs-0.1ohm calibrator"),
    ]
    best_f1 = -1
    for module, name, feats, cal, note in variants:
        print(f"Ablation {module}")
        rec, _, met = evaluate_feature_model(df_src, df_tgt, feats, "severity", "Proposed PHRC-ESC", use_calibrator=cal)
        for r in rec:
            r["model"] = module
        pred_rows.extend(rec)
        promoted = int(met["macro_f1"] >= best_f1)
        best_f1 = max(best_f1, met["macro_f1"])
        rows.append({
            "module": module,
            "name": name,
            "feature_count": len(feats),
            "accuracy": met["accuracy"],
            "macro_f1": met["macro_f1"],
            "macro_fpr": met["macro_fpr"],
            "macro_fnr": met["macro_fnr"],
            "wrong_n": met["n"] - int(round(met["accuracy"] * met["n"])),
            "promoted_to_main": promoted,
            "note": note,
        })
    final = pd.DataFrame(pred_rows)
    m4 = final[final["model"] == "M4"].sort_values("confidence", ascending=False)
    for cov in [1.0, 0.95, 0.90, 0.85, 0.80]:
        keep = m4.head(max(1, round(len(m4) * cov)))
        rows.append({
            "module": "M5",
            "name": f"M4+uncertainty rejection {int(cov*100)}% coverage",
            "feature_count": len(groups["M3"]),
            "accuracy": (keep["truth"] == keep["pred"]).mean(),
            "macro_f1": "",
            "macro_fpr": "",
            "macro_fnr": "",
            "wrong_n": int((keep["truth"] != keep["pred"]).sum()),
            "promoted_to_main": 0,
            "note": "deployment-only risk coverage; not primary accuracy",
        })
    pd.DataFrame(rows).to_csv(TABLES / "ablation_incremental_results.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(TABLES / "ablation_incremental_predictions.csv", index=False)
    return pd.DataFrame(rows)


def online_prefix_features(seq, end_idx):
    s = seq[:max(3, end_idx)]
    v = s[:, 0]
    dv = np.r_[0, np.diff(v)]
    tail = v[-max(3, len(v)//5):]
    head = v[:max(3, len(v)//5)]
    return np.array([
        math.log1p(len(v)),
        v[0], v[-1], v[-1] - v[0], tail.mean() - head.mean(),
        v.max() - v.min(), dv.min(), dv.max(), np.abs(dv).mean(),
        np.percentile(np.maximum(0, -dv), 95),
        tail.max() - tail.min(), tail[-1] - tail[0],
    ], dtype=np.float32)


def online_prefix_features_raw(t, v, current_time):
    end = int(np.searchsorted(t, current_time, side="right"))
    end = max(3, min(end, len(t)))
    tt = t[:end]
    vv = v[:end]
    dv = np.r_[0, np.diff(vv)]
    tail_n = max(3, min(len(vv), int(round(len(vv) * 0.2))))
    head_n = tail_n
    tail = vv[-tail_n:]
    head = vv[:head_n]
    duration = max(1e-6, tt[-1] - tt[0])
    return np.array([
        math.log1p(len(vv)),
        duration,
        vv[0], vv[-1], vv[-1] - vv[0],
        tail.mean() - head.mean(),
        vv.max() - vv.min(),
        (vv[-1] - vv[0]) / duration,
        dv.min(), dv.max(), np.abs(dv).mean(),
        np.percentile(np.maximum(0, -dv), 95),
        tail.max() - tail.min(),
        tail[-1] - tail[0],
    ], dtype=np.float32)


def series_cache_for(df):
    cache = {}
    for f in df["file"].unique():
        cache[f] = read_series(f)
    return cache


def run_detection_time(df_src, df_tgt, seq_cache):
    rows = []
    series_cache = series_cache_for(pd.concat([df_src, df_tgt], ignore_index=True))
    for domain, df, train_base in [("5Ah", df_src, None), ("100Ah", df_tgt, df_src)]:
        folds = make_folds(df["binary_label"].to_numpy())
        for fold, (tr, te) in enumerate(folds, 1):
            if domain == "5Ah":
                train_df = df.iloc[tr]
            else:
                train_df = pd.concat([train_base, pd.concat([df.iloc[tr]] * TARGET_COPIES)], ignore_index=True)
            X, y = [], []
            for _, row in train_df.iterrows():
                t, v = series_cache[row["file"]]
                label = int(row["binary_label"] > 0)
                duration = min(610.0, float(t[-1] - t[0]))
                for sec in np.arange(5.0, duration + 0.001, 10.0):
                    X.append(online_prefix_features_raw(t, v, t[0] + sec))
                    y.append(label)
            clf = Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=SEED))])
            clf.fit(np.vstack(X), np.array(y))
            train_scores = clf.predict_proba(np.vstack(X))[:, 1]
            best_th, best_score = 0.5, -1
            for th in np.unique(np.r_[train_scores, 0.5]):
                pred = (train_scores >= th).astype(int)
                tp = ((np.array(y) == 1) & (pred == 1)).sum()
                tn = ((np.array(y) == 0) & (pred == 0)).sum()
                fp = ((np.array(y) == 0) & (pred == 1)).sum()
                fn = ((np.array(y) == 1) & (pred == 0)).sum()
                score = 0.5 * (tp / max(1, tp + fn) + tn / max(1, tn + fp))
                if score > best_score:
                    best_score, best_th = score, th
            for _, row in df.iloc[te].iterrows():
                if row["binary_label"] == 0:
                    continue
                t, v = series_cache[row["file"]]
                duration = min(610.0, float(t[-1] - t[0]))
                consec, detected, scores = 0, duration, []
                for sec in np.arange(5.0, duration + 0.001, 1.0):
                    p = clf.predict_proba(online_prefix_features_raw(t, v, t[0] + sec).reshape(1, -1))[0, 1]
                    scores.append(p)
                    consec = consec + 1 if p >= best_th else 0
                    if consec >= 3:
                        detected = sec
                        break
                rows.append({
                    "domain": domain, "fold": fold, "file": row["file"], "name": safe_name(row["file"]),
                    "class": row["class"], "class_id": int(row["class_id"]),
                    "detection_time_s": float(detected), "censored": int(abs(detected - duration) < 1e-9),
                    "threshold": float(best_th), "max_score": float(max(scores) if scores else 0),
                    "mean_score": float(np.mean(scores) if scores else 0),
                })
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "SCI_v4_detection_time.csv", index=False)
    out[out["domain"] == "5Ah"].to_csv(TABLES / "SCI_v4_detection_time_5Ah.csv", index=False)
    out[out["domain"] == "100Ah"].to_csv(TABLES / "SCI_v4_detection_time_100Ah.csv", index=False)
    return out


def plot_sota(summary):
    plt.figure(figsize=(12.5, 6.4), dpi=200)
    tasks = ["binary", "severity"]
    models = list(summary["model"].unique())
    x = np.arange(len(models))
    width = 0.36
    for i, task in enumerate(tasks):
        vals = [summary[(summary["model"] == m) & (summary["task"] == task)]["accuracy"].iloc[0] for m in models]
        plt.bar(x + (i - 0.5) * width, vals, width, label=task, color=["#0072B2", "#D55E00"][i])
    plt.xticks(x, models, rotation=35, ha="right")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.title("Same-Data SOTA Baseline Comparison")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES / "SCI_v4_sota_same_data.png")
    plt.close()


def plot_ablation(ablation):
    main = ablation[ablation["module"] != "M5"].copy()
    plt.figure(figsize=(10.5, 5.8), dpi=200)
    colors = ["#4C78A8" if int(v) else "#B0B7C3" for v in main["promoted_to_main"]]
    plt.bar(main["module"], main["accuracy"], color=colors)
    for i, r in main.reset_index(drop=True).iterrows():
        plt.text(i, r["accuracy"] + 0.012, pct(r["accuracy"]), ha="center", fontsize=9)
        plt.text(i, 0.035, str(r["wrong_n"]) + " err", ha="center", fontsize=8, color="#374151")
    plt.ylim(0, 1.05)
    plt.ylabel("100Ah severity accuracy")
    plt.title("Incremental Ablation of Proposed Modules")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES / "SCI_v4_ablation_incremental.png")
    plt.close()


def plot_detection_time(det, domain):
    data = det[det["domain"] == domain]
    plt.figure(figsize=(9.8, 5.6), dpi=200)
    rng = np.random.default_rng(SEED)
    for cid in [1, 2, 3, 4]:
        d = data[data["class_id"] == cid]
        x = np.full(len(d), cid) + rng.uniform(-0.12, 0.12, len(d))
        plt.scatter(x, d["detection_time_s"], s=np.where(d["censored"] == 1, 34, 24), c=COLORS[cid], alpha=np.where(d["censored"] == 1, 0.35, 0.78), edgecolors="k", linewidths=np.where(d["censored"] == 1, 0.6, 0))
    plt.xticks([1, 2, 3, 4], [CLASS_LABELS[i] for i in [1, 2, 3, 4]])
    plt.ylabel("Detection time from record start (s)")
    plt.xlabel("Short-circuit resistance")
    plt.ylim(0, 640)
    plt.title(f"{domain} Online Detection Time")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES / f"SCI_v4_detection_time_{domain}.png")
    plt.close()


def plot_tsne(df, features, domain):
    data = df[df["domain"] == domain].copy()
    X = StandardScaler().fit_transform(data[features].to_numpy(dtype=np.float32))
    emb = TSNE(n_components=2, perplexity=min(20, max(5, len(data)//5)), init="pca", learning_rate="auto", random_state=SEED).fit_transform(X)
    out = data[["file", "name", "domain", "class", "class_id", "family"]].copy() if "name" in data.columns else data[["file", "domain", "class", "class_id", "family"]].copy()
    out["name"] = out["file"].map(safe_name)
    out["source_type"] = out["family"].map(infer_source_type)
    out["tsne1"] = emb[:, 0]
    out["tsne2"] = emb[:, 1]
    out.to_csv(TABLES / f"SCI_v4_tsne_{domain}.csv", index=False)
    plt.figure(figsize=(7.6, 6.2), dpi=200)
    for cid in [0, 1, 2, 3, 4]:
        mask = data["class_id"].to_numpy() == cid
        aug = data["family"].astype(str).str.contains(r"\|aug\|").to_numpy()
        plt.scatter(emb[mask & aug, 0], emb[mask & aug, 1], s=24, c=COLORS[cid], alpha=0.42, label=CLASS_LABELS[cid] if cid == 0 else None)
        plt.scatter(emb[mask & ~aug, 0], emb[mask & ~aug, 1], s=42, c=COLORS[cid], alpha=0.9, marker="^", edgecolors="k", linewidths=0.4, label=CLASS_LABELS[cid])
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.title(f"{domain} t-SNE Feature Embedding")
    handles, labels = plt.gca().get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    plt.legend(uniq.values(), uniq.keys(), fontsize=8, frameon=True, loc="best")
    plt.grid(alpha=0.15)
    plt.tight_layout()
    plt.savefig(FIGURES / f"SCI_v4_tsne_{domain}.png")
    plt.close()


def write_audit(summary, ablation, det):
    near_count = 0
    near_file = TABLES / "near_duplicate_cross_label_pairs.csv"
    if near_file.exists():
        near_count = max(0, len(pd.read_csv(near_file)))
    leakage = {}
    leak_file = TABLES / "leakage_checks.json"
    if leak_file.exists():
        leakage = json.loads(leak_file.read_text(encoding="utf-8"))
    pngs = sorted(str(p) for p in FIGURES.glob("SCI_v4_*.png"))
    lines = [
        "# Reviewer Audit v4",
        "",
        "## Executive decision",
        "",
        "- `SCI_v2_delay_scatter.png` is superseded. It should not be used as a manuscript main figure because the old delay computation produced quantized values from fixed confirmation windows.",
        "- v4 reports online detection time from record start, not physical detection delay from a measured short-circuit trigger.",
        "- SOTA comparison is now same-data/same-fold retraining across RF, SVM, CNN, LSTM, CNN-LSTM, Light-Transformer, and Proposed PHRC-ESC.",
        "- The legacy fixed-threshold 0.1 ohm rescue is superseded. v4 uses a train-fold learned Normal-vs-0.1ohm hard-boundary calibrator.",
        "",
        "## Key risks checked",
        "",
        f"- Exact-fold leakage snapshot: `{json.dumps(leakage, ensure_ascii=False)[:900]}`",
        f"- Near-duplicate cross-label pairs disclosed: {near_count}",
        "- Synthetic/augmented samples remain a limitation; v4 t-SNE marks them separately from real/raw samples.",
        "- Target-transfer is supervised/few-shot transfer because target training folds are used. Do not claim unsupervised transfer.",
        "",
        "## v4 headline metrics",
        "",
    ]
    for _, r in summary.sort_values(["task", "accuracy"], ascending=[True, False]).iterrows():
        if r["model"] == "Proposed PHRC-ESC":
            lines.append(f"- Proposed {r['task']}: accuracy {pct(r['accuracy'])}, macro-F1 {pct(r['macro_f1'])}, FPR {pct(r['macro_fpr'])}, FNR {pct(r['macro_fnr'])}.")
    lines += [
        "",
        "## Ablation interpretation rule",
        "",
        "- Only modules with `promoted_to_main=1` should be claimed as improving the primary method.",
        "- M5 uncertainty rejection is deployment-only and must not be mixed into primary accuracy.",
        "",
        "## Literature anchors",
        "",
        "- Nature Communications 2025 model-constrained deep learning for online Li-ion fault diagnosis: https://www.nature.com/articles/s41467-025-56832-8",
        "- Journal of Power Sources 2024 ViT transfer-learning battery fault diagnosis: https://doi.org/10.1016/j.jpowsour.2024.235610",
        "- Scientific Reports 2025 voltage fault diagnosis review context for RF/SVM/CNN/LSTM/GNN baselines: https://www.nature.com/articles/s41598-025-13188-9",
        "",
        "## v4 PNG outputs",
        "",
    ]
    lines += [f"- {p}" for p in pngs]
    (REPORTS / "reviewer_audit_v4.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "superseded_main_figures": ["SCI_v2_delay_scatter.png"],
        "reviewer_safe_main_png": pngs,
        "python": str(Path.cwd() / ".tools" / "python311" / "python.exe"),
        "torch": torch.__version__,
        "epochs": EPOCHS,
        "sequence_length": SEQ_LEN,
    }
    (REPORTS / "png_figure_manifest_v4.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def main():
    df, features = load_feature_tables()
    df["name"] = df["file"].map(safe_name)
    groups = feature_sets(features)
    df_src = df[df["domain"] == "5Ah"].reset_index(drop=True)
    df_tgt = df[df["domain"] == "100Ah"].reset_index(drop=True)
    print(f"loaded source={len(df_src)} target={len(df_tgt)} features={len(features)}")
    summary, _ = run_sota(df_src, df_tgt, groups["M3"], groups["M1"])
    ablation = run_ablation(df_src, df_tgt, groups)
    seq_cache = make_sequence_cache(pd.concat([df_src, df_tgt], ignore_index=True))
    det = run_detection_time(df_src, df_tgt, seq_cache)
    plot_sota(summary)
    plot_ablation(ablation)
    plot_detection_time(det, "5Ah")
    plot_detection_time(det, "100Ah")
    plot_tsne(df, groups["M3"], "5Ah")
    plot_tsne(df, groups["M3"], "100Ah")
    write_audit(summary, ablation, det)
    print(json.dumps({
        "sota_rows": int(len(summary)),
        "ablation_rows": int(len(ablation)),
        "detection_rows": int(len(det)),
        "pngs": [p.name for p in sorted(FIGURES.glob("SCI_v4_*.png"))],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
