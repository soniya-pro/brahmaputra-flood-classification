"""
tune_baselines.py
=================
Do stronger, tuned baselines change the comparison?  Tunes logistic regression,
k-NN, random forest and gradient boosting (scikit-learn) and compares them with
the ten-seed hybrid.

Protocol
    Settings are chosen by the mean ROC-AUC of the date-grouped five-fold
    cross-validation that cnn_lstm_model.py uses, on the 2020 training dates
    only.  The validation dates and all 2024 data play no part in the choice.
    The chosen setting is refitted on all training dates; forest and boosting
    with ten seeds.  Inputs are the nine features of evaluate_model.py.

The hybrid network itself was not tuned, so the comparison favours these
baselines in that respect.

Outputs (clean_graphs/ml_models/): tuned_baselines.json, tuned_baselines.txt

Run after main.py and seed_experiment.py::

    python tune_baselines.py
"""

from __future__ import annotations

import json
from itertools import product

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

import cnn_lstm_model as C
import metrics as M
from evaluate_model import flat_features, standardise
from seed_experiment import DATE_BLOCK, HYBRID, N_BOOT, SEEDS, SPACE_BLOCK, bootstrap_auc, interval

JOBS = 6


def grid(**axes):
    return [dict(zip(axes, values)) for values in product(*axes.values())]


MODELS = {
    "Logistic regression": (
        lambda seed, **p: LogisticRegression(class_weight="balanced", max_iter=5000, **p),
        grid(C=[1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0]), False),
    "k-NN": (
        lambda seed, **p: KNeighborsClassifier(**p),
        grid(n_neighbors=[15, 51, 151, 501, 1001], weights=["uniform", "distance"]), False),
    "Random forest": (
        lambda seed, **p: RandomForestClassifier(n_estimators=300, random_state=seed,
                                                 n_jobs=JOBS, **p),
        grid(max_depth=[3, 5, 8, 12], min_samples_leaf=[10, 50, 200]), True),
    "Gradient boosting": (
        lambda seed, **p: HistGradientBoostingClassifier(
            learning_rate=0.05, early_stopping=False, random_state=seed, max_features=0.5, **p),
        grid(max_iter=[25, 50, 100, 200, 400], max_leaf_nodes=[4, 8, 31],
             min_samples_leaf=[20, 200]), True),
}


def date_folds(dates, train_mask):
    """The folds of cnn_lstm_model.cross_validate."""
    train_dates = sorted(set(dates[train_mask]))
    shuffled = np.array(list(np.random.default_rng(C.SEED).permutation(train_dates)))
    return np.array_split(shuffled, C.N_FOLDS)


def cv_auc(make, params, feats, y, dates, train_mask):
    aucs = []
    for held_dates in date_folds(dates, train_mask):
        held = np.isin(dates, held_dates) & train_mask
        kept = train_mask & ~held
        x = standardise(feats[kept], feats)
        p = make(0, **params).fit(x[kept], y[kept]).predict_proba(x[held])[:, 1]
        aucs.append(M.roc_auc_score(y[held], p))
    return float(np.mean(aucs)), float(np.std(aucs))


def main():
    ds = C.load_dataset()
    y, tr, dates = ds["labels"].astype(int), ds["train"], ds["dates"]
    feats = flat_features(ds["spatial"], ds["temporal"])
    x = standardise(feats[tr], feats)
    samples = pd.read_csv(C.DATA_DIR / "samples.csv")
    space = ((samples["cell_j"] // SPACE_BLOCK).astype(str) + "_"
             + (samples["cell_i"] // SPACE_BLOCK).astype(str)).to_numpy()

    result = {"tuning": {}, "splits": {}}
    scores = {HYBRID: list(np.load(C.MODEL_DIR / "seed_predictions.npz")["hybrid"])}
    lines = ["Chosen by date-grouped cross-validation on the 2020 training dates"]
    for name, (make, candidates, seeded) in MODELS.items():
        trials = [(*cv_auc(make, p, feats, y, dates, tr), p) for p in candidates]
        best_auc, best_sd, best = max(trials, key=lambda t: t[0])
        result["tuning"][name] = {
            "chosen": best, "cv_roc_auc": best_auc, "cv_sd": best_sd,
            "trials": [{"params": p, "cv_roc_auc": a, "cv_sd": s} for a, s, p in trials]}
        lines.append(f"  {name:<21} CV ROC-AUC {best_auc:.3f} +/- {best_sd:.3f}  {best}")
        print(lines[-1], flush=True)
        scores[f"{name} (tuned)"] = [make(s, **best).fit(x[tr], y[tr]).predict_proba(x)[:, 1]
                                     for s in (SEEDS if seeded else [0])]

    for split, schemes in (("test", {"dates": (dates, DATE_BLOCK), "space": (space, 1)}),
                           ("external", {"space": (space, 1)})):
        mask = ds[split]
        sub = {n: [np.asarray(p)[mask] for p in runs] for n, runs in scores.items()}
        rows = {}
        for n, runs in sub.items():
            per = {k: [M.summary(y[mask], p)[k] for p in runs] for k in ("roc_auc", "pr_auc", "brier")}
            rows[n] = {k: {"mean": float(np.mean(v)),
                           "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None,
                           "per_seed": v} for k, v in per.items()}
            rows[n]["roc_auc_ci95"], rows[n]["hybrid_minus_model_ci95"] = {}, {}
            rows[n]["hybrid_minus_model"] = rows[HYBRID]["roc_auc"]["mean"] - rows[n]["roc_auc"]["mean"]
        for scheme, (groups, block) in schemes.items():
            boot = bootstrap_auc(y[mask], sub, groups[mask], block, N_BOOT, seed=0)
            for n in rows:
                rows[n]["roc_auc_ci95"][scheme] = interval(boot[n])
                rows[n]["hybrid_minus_model_ci95"][scheme] = interval(boot[HYBRID] - boot[n])
        result["splits"][split] = rows
        lines.append(f"\n{split} (n={int(mask.sum()):,})")
        lines.append(f"{'model':<30}{'ROC-AUC':>8}{'PR-AUC':>8}{'Brier':>7}{'hybrid - model':>16}  "
                     + "".join(f"{'95% CI ' + s:<19}" for s in schemes))
        for n, r in rows.items():
            lines.append(f"{n:<30}{r['roc_auc']['mean']:>8.3f}{r['pr_auc']['mean']:>8.3f}"
                         f"{r['brier']['mean']:>7.3f}" + ("" if n == HYBRID else
                         f"{r['hybrid_minus_model']:>+16.3f}  " + "".join(
                             f"{'[%+.3f, %+.3f]' % tuple(r['hybrid_minus_model_ci95'][s]):<19}"
                             for s in schemes)))
    text = "\n".join(lines)
    print(text)
    (C.MODEL_DIR / "tuned_baselines.json").write_text(json.dumps(result, indent=2))
    (C.MODEL_DIR / "tuned_baselines.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
