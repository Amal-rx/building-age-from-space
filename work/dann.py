"""DANN (domain-adversarial neural network) + combination with the tuned booster.

Inside one network two heads compete:
  age head   : predict the age class (trained on Madrid labels only)
  city head  : guess Madrid vs Amsterdam, connected through a GRADIENT REVERSAL layer,
               so the shared features are pushed to make the city UNGUESSABLE.
Amsterdam enters ONLY as unlabelled features (X_amsterdam). y_amsterdam is never loaded
into the analysis; the lockbox (20% of Madrid) is excluded.

Evaluation (Madrid dev set, spatial 2 km folds, 5 folds x 3 seeds):
  DANN alone | DANN without adversary (lambda=0, ablation) | tuned XGBoost |
  XGBoost + DANN (probability average) | each with neighbour smoothing
Label-free gap check: how well a city detector can still tell the cities apart
from the DANN features vs from the raw 60 features (50% = gap closed).

Usage (repo root):  python work/dann.py [--seeds 3] [--epochs 40]
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_models as cm  # noqa: E402
import tune_boosting as tb  # noqa: E402

OUT = cm.ROOT / "work" / "results" / "dann"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_both():
    with open(cm.PKL, "rb") as f:
        d = pickle.load(f)
    Xm, ym, pid, Xa = d["X_madrid"], d["y_madrid"], d["pixel_ids_madrid"].astype(np.int64), d["X_amsterdam"]
    del d  # y_amsterdam discarded unread
    return Xm, ym, pid, Xa


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class DANN(nn.Module):
    def __init__(self, d_in=60, h=256, z=64):
        super().__init__()
        self.feat = nn.Sequential(nn.Linear(d_in, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(h, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(h, z), nn.ReLU())
        self.age = nn.Sequential(nn.Linear(z, 64), nn.ReLU(), nn.Linear(64, 4))
        self.city = nn.Sequential(nn.Linear(z, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, lam=0.0):
        f = self.feat(x)
        return self.age(f), self.city(GradReverse.apply(f, lam)), f


def train_dann(Xs, ys, Xt, epochs, adversarial=True, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = DANN(Xs.shape[1]).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    counts = np.bincount(ys, minlength=5)[1:]  # pixels per class 1..4
    w = torch.tensor(len(ys) / (4 * counts), dtype=torch.float32, device=DEV)  # 'balanced' class weights
    ce, bce = nn.CrossEntropyLoss(weight=w), nn.BCEWithLogitsLoss()
    S, Y = torch.tensor(Xs, dtype=torch.float32, device=DEV), torch.tensor(ys - 1, device=DEV)
    T = torch.tensor(Xt, dtype=torch.float32, device=DEV)
    bs, steps = 512, int(np.ceil(len(S) / 512))
    for ep in range(epochs):
        net.train()
        perm_s = torch.randperm(len(S), device=DEV)
        for k in range(steps):
            p = (ep * steps + k) / (epochs * steps)
            lam = (2 / (1 + np.exp(-10 * p)) - 1) if adversarial else 0.0
            i = perm_s[k * bs:(k + 1) * bs]
            j = torch.randint(0, len(T), (len(i),), device=DEV)
            ya, cs, _ = net(S[i], lam)
            _, ct, _ = net(T[j], lam)
            loss = ce(ya, Y[i])
            if adversarial:
                loss = loss + bce(cs.squeeze(1), torch.zeros(len(i), device=DEV)) \
                            + bce(ct.squeeze(1), torch.ones(len(j), device=DEV))
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net


@torch.no_grad()
def predict(net, X):
    a, _, f = net(torch.tensor(X, dtype=torch.float32, device=DEV))
    return torch.softmax(a, 1).cpu().numpy(), f.cpu().numpy()


def city_gap(Fm, Fa):
    X = np.vstack([Fm, Fa]); c = np.r_[np.zeros(len(Fm)), np.ones(len(Fa))]
    accs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, c):
        m = LGBMClassifier(n_estimators=200, class_weight="balanced", verbose=-1, n_jobs=4).fit(X[tr], c[tr])
        accs.append(balanced_accuracy_score(c[te], m.predict(X[te])))
    return float(np.mean(accs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    best = json.loads((cm.ROOT / "work" / "results" / "tune" / "best_config.json").read_text())
    xgb_params, r_px = best["params"], best["smooth_r_px"] or 6
    print(f"device={DEV}; tuned XGBoost params {xgb_params}; smoothing r={r_px}px", flush=True)

    Xm, ym, pid, Xa = load_both()
    g = cm.block_ids(pid)
    keep = cm.dev_mask(g)
    Xm, ym, pid, g = Xm[keep], ym[keep], pid[keep], g[keep]
    Xa_n = cm.region_norm(Xa)  # Amsterdam normalised with its own stats (label-free)

    rows, t0 = [], time.time()
    gap_done = False
    for s in range(a.seeds):
        for fold, (tr, te) in enumerate(cm.spatial_folds(ym, g, 5, seed=20 + s)):
            Xtr, Xte = cm.region_norm(Xm[tr]), cm.region_norm(Xm[te])
            P = {}
            net = train_dann(Xtr, ym[tr], Xa_n, a.epochs, adversarial=True, seed=s)
            P["DANN"], Fte = predict(net, Xte)
            net0 = train_dann(Xtr, ym[tr], Xa_n, a.epochs, adversarial=False, seed=s)
            P["MLP (no adversary)"], _ = predict(net0, Xte)
            xgb = tb.make(xgb_params).fit(Xtr if best["variant"] == "regionnorm" else Xm[tr], ym[tr] - 1,
                                          sample_weight=compute_sample_weight("balanced", ym[tr]))
            P["XGBoost (tuned)"] = xgb.predict_proba(Xte if best["variant"] == "regionnorm" else Xm[te])
            P["XGBoost + DANN"] = (P["XGBoost (tuned)"] + P["DANN"]) / 2
            for k in list(P):
                P[k + " + Smooth"] = cm.smooth(P[k], pid[te].astype(float), r_px)
            for k, PP in P.items():
                p = PP.argmax(1) + 1
                rows.append({"method": k, "seed": s, "fold": fold, "macro_f1": f1_score(ym[te], p, average="macro"),
                             "accuracy": accuracy_score(ym[te], p),
                             **{f"f1_c{c}": v for c, v in zip(cm.CLASSES, f1_score(ym[te], p, average=None, labels=cm.CLASSES))}})
            if not gap_done:  # label-free domain-gap check, once
                _, Fm_all = predict(net, Xtr)
                _, Fa_all = predict(net, Xa_n)
                _, Fm0 = predict(net0, Xtr)
                _, Fa0 = predict(net0, Xa_n)
                gap = {"raw_60_features": city_gap(Xm[tr], Xa), "region_normalised": city_gap(Xtr, Xa_n),
                       "MLP_features_no_adversary": city_gap(Fm0, Fa0), "DANN_features": city_gap(Fm_all, Fa_all)}
                (OUT / "domain_gap.json").write_text(json.dumps({k: round(v, 4) for k, v in gap.items()}, indent=2))
                print("city detector balanced accuracy (50% = gap closed):", {k: f"{v:.1%}" for k, v in gap.items()}, flush=True)
                gap_done = True
            pd.DataFrame(rows).to_csv(OUT / "dann_folds.csv", index=False)
            last = pd.DataFrame(rows).query("seed==@s and fold==@fold").set_index("method").macro_f1
            print(f"seed {s + 1}/{a.seeds} fold {fold + 1}/5 {time.time() - t0:5.0f}s  " +
                  "  ".join(f"{k}={v:.3f}" for k, v in last.items()), flush=True)

    df = pd.DataFrame(rows)
    summ = df.groupby("method").agg(macro_f1=("macro_f1", "mean"), std=("macro_f1", "std"),
                                    accuracy=("accuracy", "mean"), f1_c1=("f1_c1", "mean"), f1_c2=("f1_c2", "mean"),
                                    f1_c3=("f1_c3", "mean"), f1_c4=("f1_c4", "mean")).sort_values("macro_f1", ascending=False).round(4)
    summ["error_rate"] = (1 - summ.accuracy).round(4)
    summ.to_csv(OUT / "dann_summary.csv")
    print("\n" + summ.to_string())
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
