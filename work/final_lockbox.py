"""ONE-TIME lockbox check: train on the whole Madrid dev set (80%), score once on the
locked 20% (29 unseen 2 km blocks). No choices are changed after seeing these numbers.

Pipelines (fixed before opening):
  final pick : XGBoost (tuned) + DANN, probability average, + neighbour smoothing (6 px = 180 m)
  references : XGBoost + Smooth, LightGBM + Smooth, Random Forest (Model 1 style)
DANN results are shown for 3 network seeds (mean +- std); trees are deterministic.
Amsterdam: only unlabelled X_amsterdam for the DANN adversary (y_amsterdam discarded unread).

Usage (repo root):  python -X utf8 work/final_lockbox.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_models as cm  # noqa: E402
import dann as dn  # noqa: E402
import tune_boosting as tb  # noqa: E402

OUT = cm.ROOT / "work" / "results" / "lockbox"


def score(y, P):
    p = P.argmax(1) + 1
    return {"macro_f1": f1_score(y, p, average="macro"), "accuracy": accuracy_score(y, p),
            **{f"f1_c{c}": v for c, v in zip(cm.CLASSES, f1_score(y, p, average=None, labels=cm.CLASSES))}}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "lockbox_results.csv").exists():
        sys.exit("Lockbox already opened once - results exist; not re-running.")
    best = json.loads((cm.ROOT / "work" / "results" / "tune" / "best_config.json").read_text())
    r = best["smooth_r_px"]

    Xm, ym, pid, Xa = dn.load_both()
    g = cm.block_ids(pid)
    dev = cm.dev_mask(g)
    lock = ~dev
    Xd, yd, Xl, yl, cl = Xm[dev], ym[dev], Xm[lock], ym[lock], pid[lock].astype(float)
    print(f"dev {Xd.shape}, lockbox {Xl.shape}", flush=True)
    sw = compute_sample_weight("balanced", yd)

    P = {}
    xgb = tb.make(best["params"]).fit(Xd, yd - 1, sample_weight=sw)
    P["XGBoost (tuned)"] = xgb.predict_proba(Xl)
    lgb = LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, class_weight="balanced", n_jobs=6, random_state=42,
                         verbose=-1).fit(Xd, yd)
    P["LightGBM"] = lgb.predict_proba(Xl)
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=6, random_state=42).fit(Xd, yd)
    P["Random Forest"] = rf.predict_proba(Xl)
    print("trees done", flush=True)

    rows = []
    for k, PP in P.items():
        rows.append({"method": k, "seed": 0, **score(yl, PP)})
        rows.append({"method": k + " + Smooth", "seed": 0, **score(yl, cm.smooth(PP, cl, r))})

    Xd_n, Xl_n, Xa_n = cm.region_norm(Xd), cm.region_norm(Xl), cm.region_norm(Xa)
    for s in range(3):
        net = dn.train_dann(Xd_n, yd, Xa_n, 40, adversarial=True, seed=s)
        Pd, _ = dn.predict(net, Xl_n)
        Pc = (P["XGBoost (tuned)"] + Pd) / 2
        rows.append({"method": "DANN + Smooth", "seed": s, **score(yl, cm.smooth(Pd, cl, r))})
        rows.append({"method": "XGBoost + DANN", "seed": s, **score(yl, Pc)})
        Pcs = cm.smooth(Pc, cl, r)
        rows.append({"method": "XGBoost + DANN + Smooth (FINAL)", "seed": s, **score(yl, Pcs)})
        if s == 0:
            cmx = confusion_matrix(yl, Pcs.argmax(1) + 1, labels=cm.CLASSES)
            pd.DataFrame(cmx, index=[f"true_{c}" for c in cm.CLASSES],
                         columns=[f"pred_{c}" for c in cm.CLASSES]).to_csv(OUT / "final_confusion.csv")
        print(f"DANN seed {s} done", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "lockbox_results.csv", index=False)
    summ = df.groupby("method").agg(macro_f1=("macro_f1", "mean"), seed_std=("macro_f1", "std"),
                                    accuracy=("accuracy", "mean"), f1_c1=("f1_c1", "mean"), f1_c2=("f1_c2", "mean"),
                                    f1_c3=("f1_c3", "mean"), f1_c4=("f1_c4", "mean"))
    summ = summ.sort_values("macro_f1", ascending=False).round(4)
    summ.to_csv(OUT / "lockbox_summary.csv")
    print("\n" + summ.to_string())


if __name__ == "__main__":
    main()
