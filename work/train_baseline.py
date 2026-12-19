"""Model 1: Random Forest baseline, trained and evaluated on MADRID ONLY.

Same settings as notebooks/4-Modelling.ipynb (official baseline, Macro F1 0.618 ± 0.004):
RandomForest(n_estimators=500, class_weight='balanced'), RepeatedStratifiedKFold 5 folds x 5 repeats.

Leakage guard: only Madrid keys are kept from the pickle. Amsterdam arrays (X and y) are
dropped immediately after loading and are never used here.

Usage (from the repo root):
    python work/train_baseline.py
Outputs -> work/results/ and work/models/
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PKL = ROOT / "data" / "preprocessed" / "preprocessed_data.pkl"
OUT = ROOT / "work" / "results"
MODELS = ROOT / "work" / "models"

ALLOWED_KEYS = {"X_madrid", "y_madrid", "feature_names", "pixel_ids_madrid"}
RF_PARAMS = dict(n_estimators=500, class_weight="balanced", random_state=42, n_jobs=-1)
N_FOLDS, N_REPEATS = 5, 5
CLASS_NAMES = ["1 pre-1960", "2 1960-84", "3 1984-04", "4 2004-24"]


def load_madrid_only() -> dict:
    with open(PKL, "rb") as f:
        data = pickle.load(f)
    madrid = {k: data[k] for k in ALLOWED_KEYS if k in data}
    dropped = sorted(set(data) - ALLOWED_KEYS)
    del data  # Amsterdam arrays leave memory here, unused
    print(f"Kept keys: {sorted(madrid)}")
    print(f"Dropped (not used): {dropped}")
    return madrid


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    d = load_madrid_only()
    X, y = d["X_madrid"], d["y_madrid"]
    print(f"X_madrid {X.shape}, y_madrid {y.shape}, classes {np.unique(y).tolist()}")
    print(f"NaN in X: {int(np.isnan(X).sum())}")
    dup = pd.DataFrame(X).duplicated().sum()
    print(f"Duplicate feature rows in X_madrid: {dup}")

    rskf = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=42)
    rows, oof_true, oof_pred = [], [], []
    t0 = time.time()
    for i, (tr, va) in enumerate(rskf.split(X, y), 1):
        rf = RandomForestClassifier(**RF_PARAMS).fit(X[tr], y[tr])
        p = rf.predict(X[va])
        f1 = f1_score(y[va], p, average="macro")
        per = f1_score(y[va], p, average=None)
        rows.append({"fit": i, "repeat": (i - 1) // N_FOLDS + 1, "macro_f1": f1,
                     **{f"f1_class{c}": v for c, v in zip(range(1, 5), per)}})
        if i <= N_FOLDS:  # first repeat = one clean out-of-fold prediction per pixel
            oof_true.append(y[va])
            oof_pred.append(p)
        print(f"  fit {i:2d}/{N_FOLDS * N_REPEATS}: macro-F1 {f1:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "baseline_cv_folds.csv", index=False)
    m, s = res.macro_f1.mean(), res.macro_f1.std(ddof=1)
    summary = {
        "model": "RandomForest baseline (Madrid only)",
        "cv": f"RepeatedStratifiedKFold {N_FOLDS}x{N_REPEATS}",
        "macro_f1_mean": round(m, 4),
        "macro_f1_std": round(s, 4),
        "ci95_approx": [round(m - 1.96 * s, 4), round(m + 1.96 * s, 4)],
        "per_class_f1_mean": {c: round(res[f"f1_class{c}"].mean(), 4) for c in range(1, 5)},
        "official_baseline": "0.618 ± 0.004",
    }
    (OUT / "baseline_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    yt, yp = np.concatenate(oof_true), np.concatenate(oof_pred)
    cm = confusion_matrix(yt, yp, labels=[1, 2, 3, 4], normalize="true")
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for a in range(4):
        for b in range(4):
            ax.text(b, a, f"{cm[a, b]:.2f}", ha="center", va="center",
                    color="white" if cm[a, b] > 0.5 else "#0b0b0b", fontsize=10)
    ax.set_xticks(range(4), CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(4), CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Madrid CV confusion (row-normalised)\nMacro F1 {m:.3f} ± {s:.3f}", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "baseline_confusion_madrid.png", dpi=130)

    print("Fitting final model on all of Madrid ...", flush=True)
    final = RandomForestClassifier(**RF_PARAMS).fit(X, y)
    joblib.dump({"model": final, "feature_names": d["feature_names"]},
                MODELS / "model1_rf_baseline.joblib", compress=3)
    print(f"Saved {MODELS / 'model1_rf_baseline.joblib'}  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
