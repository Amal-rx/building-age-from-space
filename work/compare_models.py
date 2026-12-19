"""Full model comparison on MADRID ONLY, with an unbiased SPATIAL split.

Methods: Random Forest (reference), LightGBM, Extra Trees, Logistic Regression,
LDA-Prototype (nearest class centre in a learned LDA space), LDA-kNN,
Ensemble (soft vote of RF+ET+LGBM+LR), and Neighbour Smoothing (stage 2 on top of
the ensemble / LightGBM, using only predictions of nearby pixels — never labels).

Variants:
  raw         features as produced by Notebook 3
  regionnorm  every region standardised with ITS OWN mean/std (train blocks with
              theirs, held-out blocks with theirs). This is the label-free
              per-city normalisation that fixes "Madrid is brighter".

Split: Madrid cut into 2 km x 2 km blocks (67 x 67 Landsat pixels). Whole blocks are held
out (random, class-balanced assignment per repeat; see spatial_folds) -> the model is
always tested on areas it never saw.
5 folds x 5 repeats = 25 tests per method, identical folds for every method.

Leakage guard: only Madrid keys are kept; Amsterdam arrays are dropped on load.

Usage (repo root):  python work/compare_models.py [--repeats 5] [--quick]
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # noqa: E402
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
PKL = ROOT / "data" / "preprocessed" / "preprocessed_data.pkl"
OUT = ROOT / "work" / "results" / "compare"
ALLOWED = {"X_madrid", "y_madrid", "pixel_ids_madrid", "feature_names"}
BLOCK = 67  # pixels; 67 x 30 m ~= 2 km
CLASSES = [1, 2, 3, 4]
SMOOTH_R = [3, 6, 10]  # neighbour radius in pixels (90 m, 180 m, 300 m)
SMOOTH_ALPHA = 0.5     # weight on the pixel's own prediction


def load():
    with open(PKL, "rb") as f:
        d = pickle.load(f)
    keep = {k: d[k] for k in ALLOWED}
    dropped = sorted(set(d) - ALLOWED)
    del d
    print("kept:", sorted(keep), "| dropped (unused):", dropped)
    return keep["X_madrid"], keep["y_madrid"], keep["pixel_ids_madrid"].astype(np.int64)


def block_ids(pid):
    """2 km block id for each pixel (px_key, py_key are 30 m grid indices)."""
    return (pid[:, 0] // BLOCK) * 100000 + (pid[:, 1] // BLOCK)


def dev_mask(groups):
    """True for pixels OUTSIDE the locked final-exam blocks (results/lockbox_blocks.json)."""
    lock = json.loads((ROOT / "work" / "results" / "lockbox_blocks.json").read_text())
    return ~np.isin(groups, lock["blocks"])


def spatial_folds(y, groups, n_splits, seed):
    """Randomly assign whole 2 km blocks to folds, keeping fold sizes and class mix balanced.

    sklearn's StratifiedGroupKFold gave IDENTICAL folds for every seed on this data
    (its shuffle only breaks ties), so repeats added no information. Here each repeat
    visits the blocks in a different random order and greedily puts each block in the
    fold where it best balances size and class mix.
    """
    rng = np.random.default_rng(seed)
    ub, inv = np.unique(groups, return_inverse=True)
    counts = np.zeros((len(ub), len(CLASSES)))
    np.add.at(counts, (inv, np.searchsorted(CLASSES, y)), 1)
    target = counts.sum(0) / n_splits
    fold_counts = np.zeros((n_splits, len(CLASSES)))
    assign = np.empty(len(ub), int)
    for b in rng.permutation(len(ub)):
        # change in squared distance from the per-fold target if block b joins fold f
        cost = [(((fold_counts[f] + counts[b]) / target - 1) ** 2).sum()
                - ((fold_counts[f] / target - 1) ** 2).sum() for f in range(n_splits)]
        f = int(np.argmin(cost))
        assign[b] = f
        fold_counts[f] += counts[b]
    fold_of_row = assign[inv]
    for f in range(n_splits):
        yield np.where(fold_of_row != f)[0], np.where(fold_of_row == f)[0]


def region_norm(X):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    return (X - mu) / sd


def models():
    return {
        "RandomForest": lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                       n_jobs=-1, random_state=42),
        "ExtraTrees": lambda: ExtraTreesClassifier(n_estimators=300, class_weight="balanced",
                                                   n_jobs=-1, random_state=42),
        "LightGBM": lambda: LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63,
                                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                           class_weight="balanced", n_jobs=-1, random_state=42,
                                           verbose=-1),
        "LogisticReg": lambda: LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0),
    }


def lda_models(Xtr, ytr, Xte):
    lda = LinearDiscriminantAnalysis(n_components=3).fit(Xtr, ytr)
    Ztr, Zte = lda.transform(Xtr), lda.transform(Xte)
    proto = NearestCentroid().fit(Ztr, ytr).predict(Zte)
    knn = KNeighborsClassifier(n_neighbors=50, weights="distance", n_jobs=-1).fit(Ztr, ytr).predict(Zte)
    return {"LDA-Prototype": proto, "LDA-kNN": knn}


def smooth(P, coords, r):
    """Average each pixel's class probabilities with its neighbours' (same held-out area)."""
    tree = cKDTree(coords)
    nbrs = tree.query_ball_point(coords, r=r)
    out = np.empty_like(P)
    for i, nb in enumerate(nbrs):
        out[i] = SMOOTH_ALPHA * P[i] + (1 - SMOOTH_ALPHA) * P[nb].mean(0)
    return out


def score(y, p):
    return {"macro_f1": f1_score(y, p, average="macro"), "accuracy": accuracy_score(y, p),
            **{f"f1_c{c}": v for c, v in zip(CLASSES, f1_score(y, p, average=None, labels=CLASSES))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="1 repeat, for a smoke test")
    a = ap.parse_args()
    reps = 1 if a.quick else a.repeats
    OUT.mkdir(parents=True, exist_ok=True)

    X, y, pid = load()
    groups = block_ids(pid)
    keep = dev_mask(groups)  # exclude the locked 20% final exam
    X, y, pid, groups = X[keep], y[keep], pid[keep], groups[keep]
    print(f"Development set (lockbox excluded): X {X.shape}, {len(np.unique(groups))} spatial blocks of ~2 km")

    rows, oof = [], {}
    rows_path = OUT / "compare_folds.csv"
    t0 = time.time()
    for rep in range(reps):
        for fold, (tr, te) in enumerate(spatial_folds(y, groups, 5, seed=rep)):
            for variant in ("raw", "regionnorm"):
                Xtr, Xte = (X[tr], X[te]) if variant == "raw" else (region_norm(X[tr]), region_norm(X[te]))
                probs, preds = {}, {}
                for name, make in models().items():
                    m = make().fit(Xtr, y[tr])
                    probs[name] = m.predict_proba(Xte)
                    preds[name] = m.classes_[probs[name].argmax(1)]
                preds.update(lda_models(Xtr, y[tr], Xte))
                probs["Ensemble"] = np.mean([probs[k] for k in ("RandomForest", "ExtraTrees", "LightGBM", "LogisticReg")], 0)
                preds["Ensemble"] = np.array(CLASSES)[probs["Ensemble"].argmax(1)]
                for base in ("Ensemble", "LightGBM"):
                    for r in SMOOTH_R:
                        Ps = smooth(probs[base], pid[te].astype(float), r)
                        preds[f"{base}+Smooth(r={r * 30}m)"] = np.array(CLASSES)[Ps.argmax(1)]
                for name, p in preds.items():
                    rows.append({"method": name, "variant": variant, "repeat": rep, "fold": fold,
                                 "n_test": len(te), **score(y[te], p)})
                    if rep == 0:
                        oof.setdefault((name, variant), [np.empty(0), np.empty(0)])
                        oof[(name, variant)][0] = np.r_[oof[(name, variant)][0], y[te]]
                        oof[(name, variant)][1] = np.r_[oof[(name, variant)][1], p]
            pd.DataFrame(rows).to_csv(rows_path, index=False)  # save progress after every fold
            last = pd.DataFrame(rows).query("repeat==@rep and fold==@fold")
            best = last.sort_values("macro_f1").iloc[-1]
            print(f"rep {rep + 1}/{reps} fold {fold + 1}/5  {time.time() - t0:5.0f}s  "
                  f"best this fold: {best.method} [{best.variant}] {best.macro_f1:.3f}", flush=True)

    df = pd.DataFrame(rows)
    summ = (df.groupby(["method", "variant"])
              .agg(macro_f1=("macro_f1", "mean"), std=("macro_f1", "std"), accuracy=("accuracy", "mean"),
                   f1_c1=("f1_c1", "mean"), f1_c2=("f1_c2", "mean"), f1_c3=("f1_c3", "mean"),
                   f1_c4=("f1_c4", "mean"), n=("macro_f1", "size"))
              .sort_values("macro_f1", ascending=False).round(4))
    summ["error_rate"] = (1 - summ["accuracy"]).round(4)
    summ.to_csv(OUT / "compare_summary.csv")
    print("\n" + summ.to_string())

    # Chart: mean ± std per method, both variants
    s = summ.reset_index()
    order = s.groupby("method").macro_f1.max().sort_values().index
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(order) + 1.5))
    col = {"raw": "#2a78d6", "regionnorm": "#eb6834"}
    for j, v in enumerate(("raw", "regionnorm")):
        sv = s[s.variant == v].set_index("method").reindex(order)
        yy = np.arange(len(order)) + (j - 0.5) * 0.3
        ax.errorbar(sv.macro_f1, yy, xerr=sv["std"], fmt="o", ms=6, color=col[v], capsize=3, lw=1.5,
                    label={"raw": "raw features", "regionnorm": "region-normalised"}[v])
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("Macro F1 on unseen 2 km areas of Madrid (mean ± std, 25 tests)")
    ax.axvline(0.618, color="#888", ls=":", lw=1)
    ax.text(0.618, len(order) - 0.4, " official baseline 0.618 (random split)", fontsize=8, color="#555")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Model comparison, spatial split (Madrid only)", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "compare_models.png", dpi=130)

    # Confusion matrix of the overall best
    bm, bv = summ.index[0]
    yt, yp = oof[(bm, bv)]
    cm = confusion_matrix(yt, yp, labels=CLASSES, normalize="true")
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "#0b0b0b")
    names = ["1 pre-1960", "2 1960-84", "3 1984-04", "4 2004-24"]
    ax.set_xticks(range(4), names, rotation=30, ha="right")
    ax.set_yticks(range(4), names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Best: {bm} [{bv}]", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "best_confusion.png", dpi=130)

    (OUT / "best.json").write_text(json.dumps({"method": bm, "variant": bv, **summ.loc[(bm, bv)].to_dict()}, indent=2))
    print(f"\nBest: {bm} [{bv}]  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
