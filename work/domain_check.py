"""Label-free check of the brightness gap between Madrid and Amsterdam.

Trains a classifier to guess the CITY (not the age) from the 60 features.
- Near 100% accuracy  -> the cities look very different (big domain gap)
- Near 50% (balanced) -> the cities look alike (gap closed)
Run on raw features and on per-city normalised features. Uses X only;
y_madrid and y_amsterdam are never loaded into the analysis.

Usage (repo root):  python work/domain_check.py
"""

import json
import pickle
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
with open(ROOT / "data" / "preprocessed" / "preprocessed_data.pkl", "rb") as f:
    d = pickle.load(f)
Xm, Xa = d["X_madrid"], d["X_amsterdam"]
del d  # labels of both cities discarded unread


def norm(X):
    sd = X.std(0)
    sd[sd == 0] = 1
    return (X - X.mean(0)) / sd


out = {}
for name, (A, B) in {"raw": (Xm, Xa), "per_city_normalised": (norm(Xm), norm(Xa))}.items():
    X = np.vstack([A, B])
    c = np.r_[np.zeros(len(A)), np.ones(len(B))]
    accs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, c):
        m = LGBMClassifier(n_estimators=200, class_weight="balanced", verbose=-1, n_jobs=-1).fit(X[tr], c[tr])
        accs.append(balanced_accuracy_score(c[te], m.predict(X[te])))
    out[name] = {"city_guess_balanced_accuracy": round(float(np.mean(accs)), 4),
                 "std": round(float(np.std(accs)), 4)}
    print(f"{name:22s} can tell the cities apart: {np.mean(accs):.1%} (50% = indistinguishable)")

(ROOT / "work" / "results" / "domain_check.json").write_text(json.dumps(out, indent=2))
