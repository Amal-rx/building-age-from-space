"""Tune gradient boosting (XGBoost on the GPU) on the Madrid DEVELOPMENT set.

- Lockbox (20% of Madrid) excluded; Amsterdam never loaded (compare_models.load drops it).
- Spatial 2 km block folds, same helper as compare_models.py.
- Stage 1: random search, each config scored on 5 spatial folds (seed 0).
- Stage 2: top 3 configs + the untuned default re-scored on 5 folds x 5 NEW seeds (10..14),
  so the final numbers are not the ones used to pick the configs.
- Optional neighbour smoothing on top (same as compare_models.smooth).

Usage (repo root):
    python work/tune_boosting.py --variant raw --configs 30 --smooth-r 6
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_models as cm  # noqa: E402

OUT = cm.ROOT / "work" / "results" / "tune"


def make(params):
    return XGBClassifier(objective="multi:softprob", tree_method="hist", device="cuda",
                         eval_metric="mlogloss", random_state=42, **params)


def sample_config(rng):
    return {
        "n_estimators": int(rng.choice([300, 500, 800, 1200])),
        "learning_rate": float(rng.choice([0.02, 0.03, 0.05, 0.08, 0.12])),
        "max_depth": int(rng.choice([4, 5, 6, 7, 8, 10])),
        "min_child_weight": float(rng.choice([1, 3, 5, 10, 20])),
        "subsample": float(rng.choice([0.6, 0.7, 0.8, 0.9, 1.0])),
        "colsample_bytree": float(rng.choice([0.5, 0.6, 0.7, 0.8, 1.0])),
        "reg_lambda": float(rng.choice([0.0, 1.0, 3.0, 10.0])),
        "gamma": float(rng.choice([0.0, 0.1, 0.5, 1.0])),
    }


DEFAULT = {"n_estimators": 600, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 1.0,
           "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "gamma": 0.0}


def evaluate(params, X, y, pid, groups, seeds, variant, smooth_r):
    out = []
    for s in seeds:
        for fold, (tr, te) in enumerate(cm.spatial_folds(y, groups, 5, seed=s)):
            Xtr, Xte = (X[tr], X[te]) if variant == "raw" else (cm.region_norm(X[tr]), cm.region_norm(X[te]))
            m = make(params).fit(Xtr, y[tr] - 1, sample_weight=compute_sample_weight("balanced", y[tr]))
            P = m.predict_proba(Xte)
            row = {"seed": s, "fold": fold}
            for tag, PP in [("plain", P)] + ([("smooth", cm.smooth(P, pid[te].astype(float), smooth_r))] if smooth_r else []):
                p = PP.argmax(1) + 1
                row[f"f1_{tag}"] = f1_score(y[te], p, average="macro")
                row[f"acc_{tag}"] = accuracy_score(y[te], p)
            out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["raw", "regionnorm"], default="raw")
    ap.add_argument("--configs", type=int, default=30)
    ap.add_argument("--smooth-r", type=int, default=6, help="neighbour radius in pixels; 0 = off")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    X, y, pid = cm.load()
    g = cm.block_ids(pid)
    keep = cm.dev_mask(g)
    X, y, pid, g = X[keep], y[keep], pid[keep], g[keep]
    print(f"dev set {X.shape} (lockbox excluded), variant={a.variant}, smooth r={a.smooth_r}px")

    rng = np.random.default_rng(0)
    configs = [DEFAULT] + [sample_config(rng) for _ in range(a.configs)]
    t0, stage1 = time.time(), []
    for i, c in enumerate(configs):
        r = evaluate(c, X, y, pid, g, [0], a.variant, 0)
        stage1.append({"config": i, **c, "f1": r.f1_plain.mean(), "std": r.f1_plain.std()})
        print(f"stage1 {i:2d}/{len(configs) - 1}  F1 {r.f1_plain.mean():.4f}  {time.time() - t0:5.0f}s  {c}", flush=True)
        pd.DataFrame(stage1).to_csv(OUT / "stage1.csv", index=False)

    s1 = pd.DataFrame(stage1).sort_values("f1", ascending=False)
    finalists = list(dict.fromkeys([0] + s1.config.head(3).tolist()))  # default + top 3
    stage2 = []
    for i in finalists:
        r = evaluate(configs[i], X, y, pid, g, list(range(10, 15)), a.variant, a.smooth_r)
        res = {"config": i, "is_default": i == 0, **configs[i]}
        for col in [c for c in r.columns if c.startswith(("f1_", "acc_"))]:
            res[col] = round(r[col].mean(), 4)
            res[col + "_std"] = round(r[col].std(), 4)
        stage2.append(res)
        print(f"stage2 config {i}: {json.dumps({k: v for k, v in res.items() if k.startswith(('f1_', 'acc_'))})}", flush=True)
    s2 = pd.DataFrame(stage2).sort_values("f1_smooth" if a.smooth_r else "f1_plain", ascending=False)
    s2.to_csv(OUT / "stage2.csv", index=False)
    best = s2.iloc[0].to_dict()
    (OUT / "best_config.json").write_text(json.dumps(
        {"variant": a.variant, "smooth_r_px": a.smooth_r, "params": configs[int(best["config"])], "scores": best},
        indent=2, default=float))
    print("\nBEST:", json.dumps(best, default=float))
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
