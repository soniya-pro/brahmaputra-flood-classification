"""
flood_experiment.py
===================
Can a model trained on some floods rank flooded cells in a flood it has not
seen?  Niger, five floods: train on four, test on the fifth, for each flood.

Uses the models of experiment_common.py.  The climatology is fitted on the
complete VIIRS maps of the four training floods, because the models' training
rows are a random subset of the cells (see niger_data.py).

Two tests per held-out flood: the VIIRS labels, and the Sentinel-2 labels of
the same flood (models are always trained on VIIRS).  Intervals resample
blocks of 10 x 10 cells and the seeds; with five floods there is no useful
interval over floods, so every flood is reported.

Outputs (clean_graphs/niger/): flood_experiment.json, flood_experiment.txt

Run after niger_data.py:  python flood_experiment.py

With --long the hybrid alone is trained for as many epochs as on the
Brahmaputra (three to five times more weight updates), to check that the result
is not due to short training; output: flood_experiment_long.json.
"""

from __future__ import annotations

import json
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

import experiment_common as E

DIR = E.BASE_DIR / "clean_graphs" / "niger"
SEEDS = 5
N_BOOT = 2_000
HYBRID, CLIM = "CNN-LSTM (hybrid)", "Climatology"
NAMES = {2018: "2018-19", 2019: "2019", 2020: "2020", 2022: "2022", 2024: "2024"}


@lru_cache(maxsize=1)
def load():
    data = np.load(DIR / "dataset.npz")
    samples = pd.read_csv(DIR / "samples.csv")
    samples["block"] = (samples["cell_j"] // E.SPACE_BLOCK).astype(str) + "_" + \
        (samples["cell_i"] // E.SPACE_BLOCK).astype(str)
    return data["spatial_raw"], data["temporal_raw"], data["labels"], samples


@lru_cache(maxsize=2)
def load_fold(held_out):
    """load() with the distance to a river mapped without the held-out flood."""
    from data_prep import extract_patches
    spatial, temporal, y, samples = load()
    data = np.load(DIR / "dataset.npz")
    distance = data["distance"][list(data["distance_without"]).index(held_out)]
    patch = extract_patches(np.log1p(distance), samples["cell_j"].to_numpy(),
                            samples["cell_i"].to_numpy())
    return np.concatenate([spatial, patch[:, None]], axis=1), temporal, y, samples


def full_climatology(held_out):
    """Flood frequency of every cell in the maps of the other floods."""
    data = np.load(DIR / "dataset.npz")
    use = data["map_season"] != held_out
    flooded = data["map_flood"][use].sum(axis=0)
    seen = flooded + data["map_dry"][use].sum(axis=0)
    return np.where(seen > 0, flooded / np.maximum(seen, 1), flooded.sum() / seen.sum())


def _job(flood, group, train, test, seed, epochs):
    E.load = lambda: load_fold(flood)              # same models, Niger data
    return flood, seed, E.fit_predict(group, train, test, seed, epochs)


def long_training(seeds=3):
    from concurrent.futures import ProcessPoolExecutor
    _, _, y, s = load()
    viirs, flood = (s["source"] == "VIIRS").to_numpy(), s["flood"].to_numpy()
    epochs = E.epoch_counts()["hybrid"]
    jobs = [(f, "hybrid", np.flatnonzero(viirs & (flood != f)), np.flatnonzero(flood == f), k, epochs)
            for f in NAMES for k in range(seeds)]
    score = np.full((seeds, len(y)), np.nan)
    with ProcessPoolExecutor(E.N_WORKERS) as pool:
        for f, seed, out in pool.map(_job, *zip(*jobs)):
            score[seed, flood == f] = out[HYBRID]
    short = np.load(DIR / "flood_predictions.npz")[HYBRID]
    result = {"epochs": epochs, "seeds": seeds}
    for sensor in ("VIIRS", "S2"):
        for f in NAMES:
            t = np.flatnonzero((s["source"] == sensor) & (flood == f))
            result[f"{sensor} {NAMES[f]}"] = {
                k: float(np.mean([E.fold_auc_bootstrap(y[t], {"m": [(p[t], flood[t])]},
                                                       s["block"].to_numpy()[t], 1, 2)[0]["m"] for p in v]))
                for k, v in (("long", score), ("main", short))}
    print(json.dumps(result, indent=2))
    (DIR / "flood_experiment_long.json").write_text(json.dumps(result, indent=2))


def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    _, _, y, s = load()
    viirs = (s["source"] == "VIIRS").to_numpy()
    flood = s["flood"].to_numpy()
    epochs = E.epoch_counts()
    n_ref = len(np.load(E.C.DATA_DIR / "dataset.npz")["train_mask"].nonzero()[0])
    jobs = []
    for f in NAMES:
        train, test = np.flatnonzero(viirs & (flood != f)), np.flatnonzero(flood == f)
        for group in (*E.NEURAL, "classical"):
            # as many weight updates as on the Brahmaputra, at least three epochs
            ep = max(3, round(epochs[group] * n_ref / len(train))) if group in epochs else None
            jobs += [(f, group, train, test, seed, ep) for seed in range(SEEDS)]
    jobs.sort(key=lambda j: -(j[5] or 5))
    print(len(jobs), "fits; epochs", sorted({(j[1], j[5]) for j in jobs if j[5]}), flush=True)
    score = {m: np.full((SEEDS, len(y)), np.nan) for m in E.MODELS}
    with ProcessPoolExecutor(E.N_WORKERS) as pool:
        futures = [pool.submit(_job, *j) for j in jobs]
        for k, fut in enumerate(as_completed(futures), 1):
            f, seed, out = fut.result()
            for m, p in out.items():
                score[m][seed, flood == f] = p
            if k % 10 == 0:
                print(f"  {k}/{len(jobs)} fits", flush=True)
    for f in NAMES:
        t = flood == f
        score[CLIM][:, t] = full_climatology(f)[s["cell_j"][t], s["cell_i"][t]]
    np.savez_compressed(DIR / "flood_predictions.npz", **score)

    result, lines = {}, []
    for sensor in ("VIIRS", "S2"):
        res = result[sensor] = {}
        for f in [*NAMES, None]:
            rows = np.flatnonzero((s["source"] == sensor) & ((flood == f) if f else True))
            runs = {m: [(p[rows], flood[rows]) for p in v] for m, v in score.items()}
            point, boot = E.fold_auc_bootstrap(y[rows], runs, s["block"].to_numpy()[rows], 1, N_BOOT)
            res[NAMES.get(f, "all")] = {"n": len(rows), "flooded": int(y[rows].sum()), "models": {
                m: {"roc_auc": point[m], "ci95": E.interval(boot[m]),
                    "hybrid_minus_model": point[HYBRID] - point[m],
                    "hybrid_minus_model_ci95": E.interval(boot[HYBRID] - boot[m])} for m in runs}}
        lines.append(f"\nNiger, train on four floods (VIIRS), test on the fifth ({sensor} labels): ROC-AUC")
        lines.append(f"{'model':<22}" + "".join(f"{k:<20}" for k in res))
        lines.append(f"{'  samples (flooded)':<22}" + "".join(
            f"{str(r['n']) + ' (' + str(r['flooded']) + ')':<20}" for r in res.values()))
        for m in E.MODELS:
            lines.append(f"{m:<22}" + "".join(
                f"{E.fmt(r['models'][m]['roc_auc'], r['models'][m]['ci95']):<20}" for r in res.values()))
        for m in ("Distance only", CLIM):
            lines.append(f"{'hybrid - ' + m:<22}"[:22] + "".join(
                f"{E.fmt_diff(r['models'][m]['hybrid_minus_model'], r['models'][m]['hybrid_minus_model_ci95']):<20}"
                for r in res.values()))
    text = "\n".join(lines).strip()
    print(text)
    (DIR / "flood_experiment.json").write_text(json.dumps(result, indent=2))
    (DIR / "flood_experiment.txt").write_text(text + "\n")


if __name__ == "__main__":
    long_training() if "--long" in sys.argv else main()
