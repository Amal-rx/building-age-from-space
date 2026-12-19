# Model comparison results (step 1 of 3: comparison → tuning → DANN)

**Winner: LightGBM + neighbour smoothing (180 m), raw features, Macro F1 0.633 ± 0.034** on unseen 2 km areas of Madrid. It beats Random Forest by +0.040 in all 25 of 25 paired tests.

## How it was tested

- **Data:** `X_madrid`, `y_madrid` (60 features from Notebook 3). Amsterdam never loaded; the training scripts drop the Amsterdam keys on load.
- **Lockbox:** 20% of Madrid (29 areas of 2 km, 15,157 pixels; `../lockbox_blocks.json`) is **excluded from everything**. It's opened once at the very end.
- **Split:** spatial 5-fold CV on the remaining 80%. Madrid is cut into 2 km × 2 km blocks, and each fold holds out whole blocks (class-balanced, about 12,000 pixels each), so every test area is unseen. 5 repeats with different random block assignments = **25 tests per method**, with **identical folds for every method**.
  - A bug was found and fixed: sklearn's `StratifiedGroupKFold` returned the same folds for every seed, which would have made the error bars falsely small.
- **Score:** Macro F1 (the mean of the 4 per-class F1s). The ± is the std over the 25 tests; spatial folds differ a lot from each other, hence about ±0.03.
- **Variants:** `raw` = Notebook 3 features. `regionnorm` = each region standardised with its own mean/std (the label-free per-city brightness fix).
- **Code:** `../../compare_models.py`. All per-test scores are in `compare_folds.csv`, the table in `compare_summary.csv`, the chart in `compare_models.png`.

## Results (raw features, mean over 25 spatial tests)

| Method | Macro F1 | ± | Accuracy | F1 old | F1 1960–84 | F1 1984–04 | F1 new |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM + Smooth 180 m** | **0.633** | 0.034 | 0.643 | 0.559 | 0.666 | 0.603 | 0.703 |
| LightGBM + Smooth 90 m | 0.632 | 0.032 | 0.642 | 0.557 | 0.664 | 0.605 | 0.703 |
| Ensemble + Smooth 90 m | 0.631 | 0.035 | 0.642 | 0.562 | 0.664 | 0.594 | 0.703 |
| Ensemble (RF+ET+LGBM+LR) | 0.612 | 0.031 | 0.621 | 0.540 | 0.641 | 0.581 | 0.686 |
| LightGBM | 0.608 | 0.028 | 0.616 | 0.532 | 0.633 | 0.585 | 0.682 |
| Random Forest | 0.593 | 0.031 | 0.602 | 0.530 | 0.620 | 0.553 | 0.670 |
| Extra Trees | 0.585 | 0.036 | 0.607 | 0.486 | 0.649 | 0.534 | 0.671 |
| Logistic Regression | 0.578 | 0.026 | 0.576 | 0.536 | 0.546 | 0.559 | 0.672 |
| LDA-kNN | 0.573 | 0.036 | 0.592 | 0.471 | 0.631 | 0.535 | 0.653 |
| LDA-Prototype | 0.570 | 0.033 | 0.567 | 0.525 | 0.546 | 0.545 | 0.663 |

The same model on a **random** split (`../baseline_summary.json`) scores 0.628 for Random Forest vs 0.593 here. The random split overstates performance by about 0.035, because neighbours leak between training and test.

**Paired gains** (same 25 folds; "wins" = tests where the first method scored higher):

| Comparison | Gain | Wins |
|---|---:|---:|
| LightGBM + Smooth vs LightGBM | +0.025 ± 0.007 | 25/25 |
| Ensemble + Smooth vs Ensemble | +0.019 ± 0.005 | 25/25 |
| LightGBM vs Random Forest | +0.015 ± 0.006 | 25/25 |
| LightGBM + Smooth vs Random Forest | +0.040 ± 0.006 | 25/25 |
| LightGBM + Smooth vs Ensemble + Smooth | +0.002 ± 0.004 | 17/25 (a tie) |

## Strengths and weaknesses

| Method | Strength | Weakness |
|---|---|---|
| **LightGBM** | Best single model; fast; handles feature interactions | Learns Madrid's absolute values; still confuses old vs 1960–84 |
| **Neighbour smoothing** | +0.02–0.025 on any model, wins 25/25; uses only predictions of nearby pixels (no labels, no coordinates as features), so it isn't tied to Madrid's map | Needs unlabelled neighbours in the target city (available); radius 90–180 m is best, 300 m starts blurring |
| Ensemble | As good as LightGBM after smoothing; more stable | Slower (4 models); no gain over LightGBM + smoothing |
| Random Forest | Simple, robust | 0.015 below LightGBM |
| Extra Trees | Good at class 2 | Worst at old buildings (F1 0.486) |
| Logistic Regression | Most "transferable" in principle (simple boundaries); balanced across classes | Lowest accuracy on class 2 |
| LDA-Prototype / kNN | Fits the professor's few-shot / metric-learning idea; tiny and fast | Weakest here; useful later if few Amsterdam labels become allowed |
| Region normalisation | Removes the city brightness level (label-free) | No gain *inside* Madrid (expected: one city). Its value is only for Amsterdam, which we can't measure without labels. A city detector still separates the cities about 100% (`../domain_check.json`), so it's not a full fix. |

## Weakest point for every method

**Old buildings (F1 about 0.53–0.56).** Partly a label issue: the most common Madrid construction year is exactly 1960, the class 1/2 boundary.

## Next steps (in progress)

1. **Tuning:** XGBoost on the GPU (`../../tune_boosting.py`). 30 random configs on 5 folds, then the top 3 re-scored on 25 fresh folds with smoothing. Output: `../tune/`.
2. **DANN:** a domain-adversarial network (`../../dann.py`) using unlabelled Amsterdam features, combined with the tuned booster. Includes an ablation without the adversary and a label-free city-gap check. Output: `../dann/`.
3. **Final:** open the lockbox once. Report the standard 5-fold (comparable to the official 0.618) and the spatial 5-fold.

## Ideas not yet tried

- Construction-event features from the raw parquet: year and size of the largest brightness/NDBI drop.
- Down-weighting labels within ±1 year of a class boundary (1960/1984/2004).
- Smoothing that weights neighbours by distance or by building coverage.

## Update: tuning and DANN results (steps 2–3 done)

**Tuning** (`../tune/`): XGBoost on the GPU, 30 random configs. Best + smoothing: 0.633 ± 0.032 vs the untuned default at 0.632. Tuning barely matters; the features are the limit.

**DANN + combination** (`../dann/`, spatial 5 folds × 3 seeds = 15 tests on the dev set; lockbox still closed):

| Method | Macro F1 | ± | Accuracy |
|---|---:|---:|---:|
| **XGBoost + DANN + Smooth** | **0.641** | 0.033 | 0.648 |
| XGBoost (tuned) + Smooth | 0.632 | 0.034 | 0.641 |
| MLP (no adversary) + Smooth | 0.629 | 0.031 | 0.633 |
| DANN + Smooth | 0.628 | 0.031 | 0.631 |

- Combining with the network: **+0.010 ± 0.007, winning 14 of 15** paired tests. The best result so far.
- The adversary itself adds nothing *inside Madrid* (DANN vs MLP: −0.000, 7/15). The Madrid gain comes from mixing a neural net with trees.
- The adversary's purpose is Amsterdam. The city detector drops from 99.3% (raw features) to 83.3% (DANN features) and 86.5% (MLP features), per `../dann/domain_gap.json`. That's partly closed, and can't be scored without Amsterdam labels.
- **Current pick: XGBoost (tuned) + DANN, probability average, then neighbour smoothing (180 m).**

## Lockbox (opened once; `../lockbox/`, script `../../final_lockbox.py`)

Trained on the whole dev set (61,106 px) and scored once on the locked 20% (15,157 px, 29 unseen blocks).

| Method | Lockbox Macro F1 | Dev CV |
|---|---:|---:|
| **XGBoost + DANN + Smooth (FINAL)** | **0.563** (± 0.002 over 3 net seeds) | 0.641 |
| DANN + Smooth | 0.558 | 0.628 |
| XGBoost (tuned) + Smooth | 0.549 | 0.632 |
| LightGBM + Smooth | 0.549 | 0.633 |
| Random Forest | 0.515 | 0.593 |

- **The ranking holds.** The final pick is best on the lockbox too (+0.014 over XGBoost + Smooth, +0.048 over RF).
- **The absolute scores are about 0.07–0.08 lower than CV** for *every* method, so these 29 blocks are a harder area, not a sign of overfitting by the chosen pipeline. Class 4 (new) drops the most (0.71 → 0.59).
- Expect Amsterdam to land nearer the lockbox level or lower, not 0.64.
