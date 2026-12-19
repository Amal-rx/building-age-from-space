# Building Age from Space

**🥇 1st place in Iraq — Hack4Dev 2026 (IAU Office of Astronomy for Development), advancing to the global round.**

Predicting when a building was built using only 40 years of free **Landsat satellite** imagery — trained on Madrid, designed to transfer to cities with almost no labelled data.

## The problem

- Each data point is one 30 m × 30 m pixel: 6 spectral bands × up to 40 yearly observations (1984–2024), 60 features after preprocessing.
- 4 age classes: before 1960 · 1960–1984 · 1984–2004 · 2004–2024.
- Labels exist for Madrid (~76,000 pixels). The model must work on a **new city** (Amsterdam), whose labels are held back by the organisers.

## How it was evaluated

A random train/test split lets neighbouring pixels (same street, same building) leak into the test set and inflates the score. So everything here is measured the strict way:

- **Spatial block cross-validation.** Madrid is cut into 2 km × 2 km blocks; each test fold is whole unseen blocks. 5 folds × 5 repeats = 25 tests per method, identical folds for every method.
- **A sealed lockbox.** 20% of Madrid (29 blocks) is set aside before any experiment and opened **once**, at the very end.
- **No Amsterdam labels, ever.** Amsterdam is used only as unlabelled pixels for domain adaptation.
- **Bug caught:** scikit-learn's `StratifiedGroupKFold` returned identical folds for every seed, which would have made the error bars look falsely small. Replaced with a custom block splitter.

## Methods

| Idea | What it does |
|---|---|
| Gradient boosting (LightGBM / tuned XGBoost) | Strongest single models on the 60 features |
| **Neighbour smoothing** (180 m) | Averages the model's predictions over nearby pixels. Buildings of the same age cluster together. Uses no labels and no coordinates, so it isn't tied to Madrid's map |
| **DANN** (domain-adversarial network) | A network with a gradient-reversal "city detector" head, pushing features to look the same for Madrid and Amsterdam |

## Results (Macro F1)

| Setting | Score |
|---|---|
| Official baseline — Random Forest, random split | 0.618 ± 0.004 |
| Same Random Forest, **spatial** split | 0.593 ± 0.031 → random splits overstate by ~0.035 |
| **Best — XGBoost + DANN + smoothing**, spatial CV | **0.641 ± 0.033** |
| Same pipeline on the sealed lockbox | 0.563 ± 0.002 |

![Model comparison](docs/compare_models.png)

Smoothing improved every model in **25 of 25** paired tests (+0.02 to +0.025). DANN reduced how well a classifier can tell the two cities apart (99% → 83%) — the domain gap shrinks but isn't closed.

**The lockbox score is lower than cross-validation.** That gap is the honest result: the held-out areas of Madrid are harder than the average fold, and it's exactly why the lockbox exists.

## Run it

The challenge data is provided by the Hack4Dev organisers and isn't included here. Place the preprocessed file at `data/preprocessed/preprocessed_data.pkl`, then:

```bash
pip install -r requirements.txt
python work/make_lockbox.py        # once: sets aside the 20% lockbox
python work/compare_models.py      # 10-method spatial comparison
python work/tune_boosting.py --variant raw --configs 30 --smooth-r 6
python work/dann.py                # domain-adversarial training
python work/final_lockbox.py       # opens the lockbox, once
```

All logs, per-fold scores and summaries are in [`work/results/`](work/results/).

## Limitations

- Old buildings are the weakest class (F1 ≈ 0.45–0.56), partly a label issue: the most common Madrid construction year is exactly 1960, the class boundary.
- The final few-shot Amsterdam evaluation is run by the organisers on their held-out labels; it isn't reproduced here.

---

Team project for Hack4Dev 2026. **My part: the modelling** — building and training the models (gradient boosting, neighbour smoothing and the DANN network).
**Amal Qasim Hasan** · AI & Robotics Engineering, Al-Nahrain University
