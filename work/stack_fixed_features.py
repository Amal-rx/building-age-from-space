"""Enhancements that keep the Notebook 3 features EXACTLY as they are (the 60 columns of X_madrid).

No new feature is computed. Everything here works on the models' PREDICTIONS:
  more networks   : 1 vs 3 MLPs averaged with LightGBM
  two-pass smooth : apply the neighbour smoothing twice
  learned smooth  : a small second-stage model that reads the pixel's predicted probabilities and
                    its neighbours' predicted probabilities (90 / 180 / 300 m) instead of a fixed average
  class balance   : re-weight the four class probabilities to maximise Macro F1 (weights found on
                    out-of-fold training predictions only)

Madrid development set, spatial 2 km folds, lockbox excluded, Amsterdam never loaded.

Usage (repo root):  py -X utf8 work/stack_fixed_features.py [--repeats 2] [--quick]
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_models as cm  # noqa: E402

warnings.filterwarnings("ignore")
OUT = cm.ROOT / "work" / "results" / "stack"
RADII = [3, 6, 10]  # pixels = 90 m, 180 m, 300 m
PICK = "LGBM + 1 MLP + Smooth (= current pick)"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def lgbm(n_trees):
    return LGBMClassifier(n_estimators=n_trees, learning_rate=0.1, num_leaves=63, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.5, class_weight="balanced", n_jobs=8, random_state=42, verbose=-1)


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(256, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 4))

    def forward(self, x):
        return self.net(x)


def fit_predict(make, Xtr, ytr, Xte, epochs, seed, bs=512):
    """Train a network on (Xtr, ytr) with balanced class weights; return class probabilities for Xte."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = make().to(DEV)
    S, Y = torch.tensor(Xtr, dtype=torch.float32, device=DEV), torch.tensor(ytr - 1, device=DEV)
    steps = int(np.ceil(len(S) / bs))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps)
    counts = np.bincount(ytr, minlength=5)[1:]
    ce = nn.CrossEntropyLoss(weight=torch.tensor(len(ytr) / (4 * counts), dtype=torch.float32, device=DEV))
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(S), device=DEV)
        for k in range(steps):
            i = perm[k * bs:(k + 1) * bs]
            if len(i) < 2:
                continue
            loss = ce(net(S[i]), Y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    net.eval()
    with torch.no_grad():
        T = torch.tensor(Xte, dtype=torch.float32, device=DEV)
        return np.concatenate([torch.softmax(net(T[a:a + 8192]), 1).cpu().numpy() for a in range(0, len(T), 8192)])


def zs(X):
    """Standardise a region with its own mean/std (label-free). The 60 columns stay the same columns."""
    mu, sd = X.mean(0, keepdims=True), X.std(0, keepdims=True)
    sd[sd == 0] = 1
    return ((X - mu) / sd).astype(np.float32)


def neighbour_means(coords, P, radii=RADII):
    """Mean predicted probabilities of the pixels within r (self included), for each r."""
    tree, n, out = cKDTree(coords), len(coords), []
    for r in radii:
        p = tree.query_pairs(r, output_type="ndarray")
        i = np.r_[p[:, 0], p[:, 1], np.arange(n)]
        j = np.r_[p[:, 1], p[:, 0], np.arange(n)]
        A = sparse.csr_matrix((np.ones(len(i), np.float32), (i, j)), shape=(n, n))
        out.append(sparse.diags(1 / np.asarray(A.sum(1)).ravel()) @ A @ P)
    return out


def smooth(P, coords):
    """Same rule as compare_models.smooth (r = 180 m, half own prediction, half neighbours)."""
    return 0.5 * P + 0.5 * neighbour_means(coords, P, [6])[0]


def stage2_inputs(P, coords):
    return np.log(np.hstack([P] + neighbour_means(coords, P)) + 1e-4)


def tune_class_weights(P, y):
    """Coordinate search for 4 multipliers that maximise Macro F1 of argmax(P * w)."""
    w, grid = np.ones(4), np.round(np.arange(0.6, 1.61, 0.05), 2)
    for _ in range(3):
        for c in range(4):
            scores = []
            for v in grid:
                ww = w.copy()
                ww[c] = v
                scores.append(f1_score(y, (P * ww).argmax(1) + 1, average="macro"))
            w[c] = grid[int(np.argmax(scores))]
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--quick", action="store_true", help="1 fold, tiny models: smoke test only")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    n_trees, epochs = (30, 2) if a.quick else (300, 40)

    X, y, pid = cm.load()
    g = cm.block_ids(pid)
    keep = cm.dev_mask(g)
    X, y, pid, g = X[keep].astype(np.float32), y[keep], pid[keep], g[keep]
    coords = pid.astype(float)
    print(f"dev {X.shape} - the 60 notebook features, unchanged", flush=True)

    rows, t0 = [], time.time()
    tag = "quick" if a.quick else "full"
    for rep in range(1 if a.quick else a.repeats):
        for fold, (tr, te) in enumerate(cm.spatial_folds(y, g, 5, seed=rep)):
            # base models on the outer training part
            L = lgbm(n_trees).fit(X[tr], y[tr]).predict_proba(X[te])
            M = [fit_predict(lambda: MLP(60), zs(X[tr]), y[tr], zs(X[te]), epochs, s) for s in range(3)]
            P1, P3 = (L + M[0]) / 2, (L + np.mean(M, 0)) / 2

            # out-of-fold predictions for the training pixels (inner spatial folds), needed by stage 2
            oof = np.zeros((len(tr), 4), np.float32)
            for itr, ite in cm.spatial_folds(y[tr], g[tr], 5, seed=100 + rep):
                a_, b_ = tr[itr], tr[ite]
                Li = lgbm(n_trees).fit(X[a_], y[a_]).predict_proba(X[b_])
                Mi = fit_predict(lambda: MLP(60), zs(X[a_]), y[a_], zs(X[b_]), epochs, 0)
                oof[ite] = (Li + Mi) / 2
            Ztr = stage2_inputs(oof, coords[tr])
            lr = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(Ztr, y[tr])
            gb = LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=100,
                                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                                n_jobs=8, random_state=42, verbose=-1).fit(Ztr, y[tr])
            w = tune_class_weights(smooth(oof, coords[tr]), y[tr])

            S1, S3 = smooth(P1, coords[te]), smooth(P3, coords[te])
            R = {
                "LGBM + Smooth": smooth(L, coords[te]),
                PICK: S1,
                "LGBM + 3 MLPs + Smooth": S3,
                "pick + two-pass Smooth": smooth(S1, coords[te]),
                "pick + class re-weighting": S1 * w,
                "pick + learned smoothing (logistic)": lr.predict_proba(stage2_inputs(P1, coords[te])),
                "pick + learned smoothing (boosted)": gb.predict_proba(stage2_inputs(P1, coords[te])),
                "3 MLPs + learned smoothing (logistic)": lr.predict_proba(stage2_inputs(P3, coords[te])),
                "3 MLPs + learned smoothing (boosted)": gb.predict_proba(stage2_inputs(P3, coords[te])),
            }
            R["3 MLPs + learned (logistic+boosted avg)"] = (R["3 MLPs + learned smoothing (logistic)"]
                                                           + R["3 MLPs + learned smoothing (boosted)"]) / 2
            for k, PP in R.items():
                p = PP.argmax(1) + 1
                rows.append({"method": k, "repeat": rep, "fold": fold, "macro_f1": f1_score(y[te], p, average="macro"),
                             **{f"f1_c{c}": v for c, v in zip(cm.CLASSES, f1_score(y[te], p, average=None, labels=cm.CLASSES))}})
            pd.DataFrame(rows).to_csv(OUT / f"stack_folds_{tag}.csv", index=False)
            last = pd.DataFrame(rows).query("repeat==@rep and fold==@fold").set_index("method").macro_f1
            print(f"rep {rep} fold {fold + 1}/5 {time.time() - t0:5.0f}s  pick={last[PICK]:.3f}  "
                  f"best={last.idxmax()} {last.max():.3f}  class weights {w.tolist()}", flush=True)
            if a.quick:
                break

    df = pd.DataFrame(rows)
    piv = df.pivot_table(index=["repeat", "fold"], columns="method", values="macro_f1")
    d = piv.sub(piv[PICK], axis=0)
    summ = df.groupby("method").agg(macro_f1=("macro_f1", "mean"), std=("macro_f1", "std"), f1_c1=("f1_c1", "mean"),
                                    f1_c2=("f1_c2", "mean"), f1_c3=("f1_c3", "mean"), f1_c4=("f1_c4", "mean"))
    summ["gain_vs_pick"], summ["gain_std"], summ["wins"], summ["n"] = d.mean(), d.std(), (d > 0).sum(), len(piv)
    summ = summ.sort_values("macro_f1", ascending=False).round(4)
    summ.to_csv(OUT / f"stack_summary_{tag}.csv")
    print("\n" + summ.to_string())
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
