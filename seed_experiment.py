"""
seed_experiment.py
==================
Are the differences between the models real?  Repeats the final training of the
hybrid, CNN-only and LSTM-only models (and the random forest) with ten seeds and
puts confidence intervals on every ROC-AUC and on every difference to the hybrid.

Seeds
    Seed s sets the weight initialisation, dropout and batch order.  Data split,
    hyperparameters and number of epochs are those of cnn_lstm_model.py; the
    epoch count comes from training_report.json and is not re-selected per seed.

Confidence intervals
    Samples are not independent: cells of one date share the weather input and
    neighbouring cells flood together.  The bootstrap therefore resamples whole
    groups, not samples, and reports each scheme separately:

    dates    circular blocks of three consecutive observation dates (test only;
             the external set has a single date)
    space    blocks of 10 x 10 cells, about 11 km

    Every replicate also redraws the seeds of the models that have them.  The
    same replicate is used for both models of a difference (paired bootstrap).

    The test set is a single flood event, so the intervals describe sampling
    error within that event, NOT the spread to be expected on other floods.

Outputs (clean_graphs/ml_models/)
    seed_experiment.json      per-seed metrics, intervals and differences
    seed_experiment.txt       readable summary
    seed_predictions.npz      probabilities of every seed (rows as samples.csv)

Run after main.py::

    python seed_experiment.py
"""

from __future__ import annotations

import os

N_WORKERS = min(6, max(1, (os.cpu_count() or 2) // 2))
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")      # one BLAS thread per worker process

import json                                             # noqa: E402
import sys                                              # noqa: E402
import time                                             # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path                                # noqa: E402

import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import cnn_lstm_model as C                              # noqa: E402
import metrics as M                                     # noqa: E402

SEEDS = list(range(10))
N_BOOT = 10_000
DATE_BLOCK = 3
SPACE_BLOCK = 10
HYBRID = "CNN-LSTM (hybrid)"
NAMES = {"hybrid": HYBRID, "cnn": "CNN only", "lstm": "LSTM only"}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_once(kind: str, seed: int, n_epochs: int):
    """Train one model; returns its raw probabilities for every sample."""
    ds = C.load_dataset()
    x_sp, x_tp, y, tr, va = (ds[k] for k in ("spatial", "temporal", "labels", "train", "val"))
    model = C.build_model(kind, x_sp.shape[1:], x_tp.shape[2], seed=seed)
    hist = C.train_model(model, x_sp[tr], x_tp[tr], y[tr],
                         x_val_spatial=x_sp[va], x_val_temporal=x_tp[va], y_val=y[va],
                         epochs=n_epochs, batch_size=C.BATCH, lr=C.LR,
                         pos_weight=C.class_weight(y[tr]), patience=C.PATIENCE,
                         verbose=False, seed=seed)
    return kind, seed, model.predict_proba(x_sp, x_tp), int(hist["best_epoch"])


def forest_once(seed: int):
    from evaluate_model import flat_features
    from ml_baselines import RandomForestND
    ds = C.load_dataset()
    x = flat_features(ds["spatial"], ds["temporal"])
    tr = ds["train"]
    rf = RandomForestND(n_estimators=40, max_depth=8, min_samples_leaf=10,
                        subsample=0.8, seed=1000 * seed)   # trees use seed, seed+1, ...
    return "forest", seed, rf.fit(x[tr], ds["labels"][tr]).predict_proba(x), None


# ---------------------------------------------------------------------------
# Grouped bootstrap
# ---------------------------------------------------------------------------
def win_matrix(y, scores, groups, n_groups):
    """U[k, l]: summed wins of flooded samples of group k over dry ones of l.

    With group multiplicities w the ROC-AUC of a resample is
    w'Uw / (w'P * w'N), so replicates need no re-ranking.
    """
    U = np.zeros((n_groups, n_groups))
    pos, neg = y == 1, y == 0
    pos_scores, pos_groups = scores[pos], groups[pos]
    for l in range(n_groups):
        dry = np.sort(scores[neg & (groups == l)])
        if len(dry):
            wins = 0.5 * (np.searchsorted(dry, pos_scores, "left")
                          + np.searchsorted(dry, pos_scores, "right"))
            U[:, l] = np.bincount(pos_groups, weights=wins, minlength=n_groups)
    return U


def group_weights(n_groups, block, n_boot, rng):
    """Multiplicity of each group in every replicate (circular block bootstrap)."""
    n_blocks = int(np.ceil(n_groups / block))
    starts = rng.integers(0, n_groups, size=(n_boot, n_blocks))
    picks = (starts[:, :, None] + np.arange(block)) % n_groups
    picks = picks.reshape(n_boot, -1)[:, :n_groups]
    weights = np.zeros((n_boot, n_groups))
    np.add.at(weights, (np.arange(n_boot)[:, None], picks), 1.0)
    return weights


def bootstrap_auc(y, scores_by_model, groups, block, n_boot, seed):
    """{model: n_boot AUC values averaged over redrawn seeds} (NaN if one class)."""
    rng = np.random.default_rng(seed)
    codes, groups = np.unique(groups, return_inverse=True)
    n = len(codes)
    w = group_weights(n, block, n_boot, rng)
    n_pos = np.bincount(groups, weights=y == 1, minlength=n)
    n_neg = np.bincount(groups, weights=y == 0, minlength=n)
    pairs = (w @ n_pos) * (w @ n_neg)
    out = {}
    for name, runs in scores_by_model.items():
        auc = np.empty((len(runs), n_boot))
        for s, scores in enumerate(runs):
            U = win_matrix(y, np.asarray(scores, dtype="float64"), groups, n)
            with np.errstate(invalid="ignore", divide="ignore"):
                auc[s] = np.where(pairs > 0, ((w @ U) * w).sum(axis=1) / pairs, np.nan)
        draws = rng.integers(0, len(runs), size=(len(runs), n_boot))
        out[name] = np.take_along_axis(auc, draws, axis=0).mean(axis=0)
    return out


def interval(values):
    lo, hi = np.nanpercentile(values, [2.5, 97.5])
    return [float(lo), float(hi)]


# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    from evaluate_model import fit_baselines

    ds = C.load_dataset()
    samples = pd.read_csv(C.DATA_DIR / "samples.csv")
    y = ds["labels"].astype(int)
    if not np.array_equal(samples["label"].to_numpy(), y):
        raise SystemExit("samples.csv does not match dataset.npz: run data_prep.py again")
    training = json.loads(C.TRAIN_REPORT.read_text())
    epochs = {k: training[f"final_{k}"]["n_epochs"] for k in NAMES}
    print(f"{len(SEEDS)} seeds, {N_WORKERS} workers, epochs {epochs}", flush=True)

    runs = {k: [None] * len(SEEDS) for k in [*NAMES, "forest"]}
    best_epochs = {k: [None] * len(SEEDS) for k in NAMES}
    with ProcessPoolExecutor(N_WORKERS) as pool:
        # longest jobs first
        jobs = [pool.submit(train_once, k, s, epochs[k])
                for k in sorted(NAMES, key=lambda k: -epochs[k]) for s in SEEDS]
        jobs += [pool.submit(forest_once, s) for s in SEEDS]
        for i, job in enumerate(as_completed(jobs), 1):
            kind, seed, probs, best = job.result()
            runs[kind][SEEDS.index(seed)] = probs
            if best is not None:
                best_epochs[kind][SEEDS.index(seed)] = best
            print(f"  {i:>2}/{len(jobs)} {kind} seed {seed} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    fixed, _, _ = fit_baselines(ds["spatial"], ds["temporal"], ds["labels"], ds["train"], samples)
    scores = {NAMES[k]: runs[k] for k in NAMES}
    for name, probs in fixed.items():
        scores[name] = runs["forest"] if name == "Random forest" else [probs]

    space = (samples["cell_j"] // SPACE_BLOCK).astype(str) + "_" + \
        (samples["cell_i"] // SPACE_BLOCK).astype(str)
    schemes = {"test": {"dates": (samples["date"], DATE_BLOCK), "space": (space, 1)},
               "external": {"space": (space, 1)}}

    result = {"seeds": SEEDS, "n_bootstrap": N_BOOT, "epochs": epochs,
              "best_epochs": best_epochs, "splits": {}}
    lines = []
    for split, split_schemes in schemes.items():
        mask = ds[split]
        ys = y[mask]
        sub = {name: [p[mask] for p in r] for name, r in scores.items()}
        rows = {}
        for name, r in sub.items():
            per_seed = [M.summary(ys, p) for p in r]
            rows[name] = {"n_seeds": len(r)}
            for metric in ("roc_auc", "pr_auc", "brier", "f1"):
                v = np.array([m[metric] for m in per_seed])
                rows[name][metric] = {
                    "mean": float(v.mean()),
                    "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
                    "per_seed": v.tolist()}
        hybrid_auc = np.array(rows[HYBRID]["roc_auc"]["per_seed"])
        for name in rows:
            rows[name]["roc_auc_ci95"] = {}
            if name != HYBRID:
                other = np.array(rows[name]["roc_auc"]["per_seed"])
                rows[name]["hybrid_minus_model"] = {
                    "mean": float(hybrid_auc.mean() - other.mean()), "ci95": {},
                    # hybrid seeds that beat the other model's mean
                    "hybrid_seeds_above": int((hybrid_auc > other.mean()).sum())}
        n_groups = {}
        for scheme, (groups, block) in split_schemes.items():
            g = groups[mask].to_numpy()
            n_groups[scheme] = int(len(np.unique(g)))
            boot = bootstrap_auc(ys, sub, g, block, N_BOOT, seed=0)
            for name in rows:
                rows[name]["roc_auc_ci95"][scheme] = interval(boot[name])
                if name != HYBRID:
                    rows[name]["hybrid_minus_model"]["ci95"][scheme] = \
                        interval(boot[HYBRID] - boot[name])
        result["splits"][split] = {"n": int(mask.sum()), "n_groups": n_groups, "models": rows}

        fmt = lambda ci: f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"                     # noqa: E731
        lines.append(f"\n{split}: n={int(mask.sum()):,}, groups {n_groups}")
        lines.append(f"{'model':<22}{'ROC-AUC':>8}{'seed SD':>9}  "
                     + "".join(f"{'95% CI ' + s:<19}" for s in split_schemes)
                     + f"{'hybrid - model':>15}  "
                     + "".join(f"{'95% CI ' + s:<19}" for s in split_schemes) + "hybrid seeds above")
        for name, r in rows.items():
            sd = r["roc_auc"]["sd"]
            line = (f"{name:<22}{r['roc_auc']['mean']:>8.3f}"
                    f"{'-' if sd is None else format(sd, '.3f'):>9}  "
                    + "".join(f"{fmt(r['roc_auc_ci95'][s]):<19}" for s in split_schemes))
            if name != HYBRID:
                d = r["hybrid_minus_model"]
                line += (f"{d['mean']:>+15.3f}  "
                         + "".join(f"{fmt(d['ci95'][s]):<19}" for s in split_schemes)
                         + f"{d['hybrid_seeds_above']}/{len(SEEDS)}")
            lines.append(line)
    lines.append("\nIntervals cover sampling within one flood event and the choice of seed, "
                 "not other floods.\n(*) uses flood observations of earlier dates.")

    text = "\n".join(lines)
    print(text)
    (C.MODEL_DIR / "seed_experiment.json").write_text(json.dumps(result, indent=2))
    (C.MODEL_DIR / "seed_experiment.txt").write_text(text.lstrip() + "\n")
    np.savez_compressed(C.MODEL_DIR / "seed_predictions.npz", seeds=np.array(SEEDS),
                        **{k: np.array(r, dtype="float32") for k, r in runs.items()})
    print(f"\ntotal runtime {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
