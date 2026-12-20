"""
experiment_common.py
====================
Shared code of split_experiment.py and sensor_experiment.py: fit one model on
an arbitrary training subset, and score predictions with grouped intervals.

Differences to the main protocol, the same for every design that is compared:

* inputs are normalised with the statistics of the training subset only
* there is no validation set and no early stopping, so nothing is selected on
  held-out data; the neural models run a fixed number of epochs, taken from
  training_report.json
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")      # one BLAS thread per worker process

import json                                             # noqa: E402
import sys                                              # noqa: E402
import time                                             # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from functools import lru_cache                         # noqa: E402
from pathlib import Path                                # noqa: E402

import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import cnn_lstm_model as C                              # noqa: E402
from ml_baselines import (CellClimatology, KNNClassifier,  # noqa: E402
                          LogisticRegressionND, RandomForestND)
from seed_experiment import (N_WORKERS, SPACE_BLOCK, group_weights,  # noqa: E402
                             interval, win_matrix)

NEURAL = {"hybrid": "CNN-LSTM (hybrid)", "cnn": "CNN only", "lstm": "LSTM only"}
CLASSICAL = ["Logistic regression", "k-NN (k=15)", "Random forest",
             "Distance only", "Climatology"]
MODELS = [*NEURAL.values(), *CLASSICAL]


@lru_cache(maxsize=1)
def load():
    """(raw spatial, raw temporal, labels, samples)."""
    data = np.load(C.DATA_DIR / "dataset.npz")
    samples = pd.read_csv(C.DATA_DIR / "samples.csv")
    labels = data["labels"]
    if not np.array_equal(samples["label"].to_numpy(), labels):
        raise SystemExit("samples.csv does not match dataset.npz: run data_prep.py again")
    samples["block"] = (samples["cell_j"] // SPACE_BLOCK).astype(str) + "_" + \
        (samples["cell_i"] // SPACE_BLOCK).astype(str)
    return data["spatial_raw"], data["temporal_raw"], labels, samples


def epoch_counts():
    report = json.loads(C.TRAIN_REPORT.read_text())
    return {kind: int(report[f"final_{kind}"]["n_epochs"]) for kind in NEURAL}


def normalise(x, train_idx, channel_axis):
    axes = tuple(a for a in range(x.ndim) if a != channel_axis)
    ref = x[train_idx].astype("float64")
    mean = ref.mean(axis=axes, keepdims=True)
    std = ref.std(axis=axes, keepdims=True)
    std[std == 0] = 1.0
    return ((x - mean) / std).astype("float32")


def fit_predict(group, train_idx, test_idx, seed, n_epochs=None):
    """Scores of the test rows: {model name: array}.

    ``group`` is 'hybrid', 'cnn', 'lstm' or 'classical' (all others at once).
    """
    from evaluate_model import flat_features, standardise

    x_sp, x_tp, y, samples = load()
    both = np.r_[train_idx, test_idx]
    tr = np.arange(len(train_idx))
    sp = normalise(x_sp[both], tr, 1)
    tp = normalise(x_tp[both], tr, 2)
    y_tr = y[train_idx]
    n = len(tr)

    if group in NEURAL:
        model = C.build_model(group, sp.shape[1:], tp.shape[2], seed=seed)
        C.train_model(model, sp[:n], tp[:n], y_tr, epochs=n_epochs, batch_size=C.BATCH,
                      lr=C.LR, pos_weight=C.class_weight(y_tr), patience=10 ** 9,
                      lr_patience=10 ** 9, verbose=False, seed=seed)
        return {NEURAL[group]: model.predict_proba(sp[n:], tp[n:])}

    feats = flat_features(sp, tp)
    feats_s = standardise(feats[:n], feats)
    cells = samples[["cell_j", "cell_i"]].to_numpy()[both]
    logreg = LogisticRegressionND(C=1.0, class_weight="balanced", max_iter=800)
    knn = KNNClassifier(n_neighbors=15, weights="distance")
    forest = RandomForestND(n_estimators=40, max_depth=8, min_samples_leaf=10,
                            subsample=0.8, seed=1000 * seed)
    dist = LogisticRegressionND(C=1.0, class_weight="balanced", max_iter=800)
    return {
        "Logistic regression": logreg.fit(feats_s[:n], y_tr).predict_proba(feats_s[n:])[:, 1],
        "k-NN (k=15)": knn.fit(feats_s[:n], y_tr).predict_proba(feats_s[n:])[:, 1],
        "Random forest": forest.fit(feats[:n], y_tr).predict_proba(feats[n:]),
        "Distance only": dist.fit(feats_s[:n, 2:3], y_tr).predict_proba(feats_s[n:, 2:3])[:, 1],
        "Climatology": CellClimatology().fit(cells[:n], y_tr).predict_proba(cells[n:]),
    }


def _job(key, group, train_idx, test_idx, seed, n_epochs):
    return key, test_idx, fit_predict(group, train_idx, test_idx, seed, n_epochs)


def run_jobs(jobs):
    """Run [(key, group, train_idx, test_idx, seed, n_epochs)] in parallel."""
    t0 = time.time()
    jobs = sorted(jobs, key=lambda j: -(j[5] or 5) * len(j[2]))      # longest first
    with ProcessPoolExecutor(N_WORKERS) as pool:
        futures = [pool.submit(_job, *j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            if i % 20 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} fits ({(time.time() - t0) / 60:.1f} min)", flush=True)
            yield f.result()


# ---------------------------------------------------------------------------
def fold_auc_bootstrap(y, runs_by_model, groups, block, n_boot, seed=0):
    """Grouped bootstrap of the ROC-AUC computed within folds.

    ``runs_by_model``: {name: [(scores, fold id per row), ...]}, one entry per
    repeat.  Only flooded/dry pairs scored by the same fitted model (same fold)
    are compared, because scores of different models are on different scales.
    Returns ({name: point estimate}, {name: n_boot replicates}); repeats are
    averaged, and redrawn in every replicate.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    codes, g = np.unique(np.asarray(groups), return_inverse=True)
    n = len(codes)
    w = group_weights(n, block, n_boot, rng)
    points, boots = {}, {}
    for name, runs in runs_by_model.items():
        auc = np.empty((len(runs), n_boot))
        point = []
        for r, (scores, folds) in enumerate(runs):
            U, pairs = np.zeros((n, n)), np.zeros((n, n))
            for f in np.unique(folds):
                m = folds == f
                U += win_matrix(y[m], np.asarray(scores, dtype="float64")[m], g[m], n)
                pairs += np.outer(np.bincount(g[m], weights=y[m] == 1, minlength=n),
                                  np.bincount(g[m], weights=y[m] == 0, minlength=n))
            point.append(U.sum() / pairs.sum())
            den = ((w @ pairs) * w).sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                auc[r] = np.where(den > 0, ((w @ U) * w).sum(axis=1) / den, np.nan)
        draws = rng.integers(0, len(runs), size=(len(runs), n_boot))
        boots[name] = np.take_along_axis(auc, draws, axis=0).mean(axis=0)
        points[name] = float(np.mean(point))
    return points, boots


def fmt(value, ci=None):
    return f"{value:.3f}" if ci is None else f"{value:.3f} [{ci[0]:.2f}, {ci[1]:.2f}]"


def fmt_diff(value, ci):
    return f"{value:+.3f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"


__all__ = ["BASE_DIR", "C", "CLASSICAL", "MODELS", "NEURAL", "epoch_counts", "fit_predict",
           "fmt", "fmt_diff", "fold_auc_bootstrap", "interval", "load", "run_jobs"]
