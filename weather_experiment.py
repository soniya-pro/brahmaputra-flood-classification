"""
weather_experiment.py
=====================
Does weather add skill to a table of past floods?  Niger, each of the five
floods left out in turn, as in flood_experiment.py.

Every model is fitted twice: on flood history and distance to the river, and
on the same inputs plus rainfall and soil moisture.  The difference between the
two is the value of the weather.

Flood history is the climatology of flood_experiment.py, as a 5 x 5 patch.  A
training row of flood g must not see its own flood in it, so its history comes
from the maps of the other training floods; a test row uses all four training
floods.  The held-out flood never enters.

Outputs (clean_graphs/niger/): weather_experiment.json, weather_experiment.txt

Run after niger_data.py and main.py:  python weather_experiment.py
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

import experiment_common as E
import flood_experiment as X
from data_prep import extract_patches

SEEDS = 5
EPOCHS = 5                   # flood_experiment.py --long: longer training scores no better
N_BOOT = 2_000
RAIN, SOIL, DISTANCE, HISTORY = range(4)                # spatial channels
CLIM = "Climatology"
FITTED = ["Logistic regression", "Random forest", "Gradient boosting", "Neural network"]


@lru_cache(maxsize=8)
def history(excluded):
    """Share of flooded observations per cell, without the ``excluded`` floods."""
    maps = _maps()
    use = ~np.isin(maps["season"], excluded)
    flooded = maps["flood"][use].sum(axis=0)
    seen = flooded + maps["dry"][use].sum(axis=0)
    return np.where(seen > 0, flooded / np.maximum(seen, 1), flooded.sum() / seen.sum())


@lru_cache(maxsize=1)
def _maps():
    data = np.load(X.DIR / "dataset.npz")
    return {"flood": data["map_flood"], "dry": data["map_dry"], "season": data["map_season"]}


def inputs(held_out):
    """Spatial input with the history channel that is valid for this fold."""
    spatial, temporal, y, s = X.load_fold(held_out)
    flood = s["flood"].to_numpy()
    j, i = s["cell_j"].to_numpy(), s["cell_i"].to_numpy()
    patch = np.empty((len(y), 1, *spatial.shape[2:]), "float32")
    for g in X.NAMES:
        rows = flood == g
        patch[rows, 0] = extract_patches(history(tuple(sorted({held_out, g}))), j[rows], i[rows])
    return np.concatenate([spatial, patch], axis=1), temporal


def table(spatial, temporal, weather):
    """Inputs of the models that take one row per sample."""
    cols = [spatial[:, HISTORY, 2, 2], spatial[:, HISTORY].mean(axis=(1, 2)),
            spatial[:, DISTANCE, 2, 2]]
    if weather:
        cols += [spatial[:, RAIN, 2, 2], *temporal[:, -1].T, *temporal.mean(axis=1).T]
    return np.stack(cols, axis=1)


def fit(held_out, name, weather, seed, epochs):
    from evaluate_model import standardise
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    _, _, y, s = X.load()
    flood = s["flood"].to_numpy()
    train = np.flatnonzero((flood != held_out) & (s["source"] == "VIIRS").to_numpy())
    test = np.flatnonzero(flood == held_out)
    spatial, temporal = inputs(held_out)
    if name == "Neural network":
        # without weather there is no time series, so only the CNN branch remains
        channels = [RAIN, SOIL, DISTANCE, HISTORY] if weather else [DISTANCE, HISTORY]
        kind = "hybrid" if weather else "cnn"
        both, n = np.r_[train, test], len(train)
        sp = E.normalise(spatial[both][:, channels], np.arange(n), 1)
        tp = E.normalise(temporal[both], np.arange(n), 2)
        model = E.C.build_model(kind, sp.shape[1:], tp.shape[2], seed=seed)
        E.C.train_model(model, sp[:n], tp[:n], y[train], epochs=epochs, batch_size=E.C.BATCH,
                        lr=E.C.LR, pos_weight=E.C.class_weight(y[train]), patience=10 ** 9,
                        lr_patience=10 ** 9, verbose=False, seed=seed)
        p = model.predict_proba(sp[n:], tp[n:])
    else:
        x = table(spatial, temporal, weather)
        if name == "Logistic regression":
            x = standardise(x[train], x)
            model = LogisticRegression(max_iter=2000)
        elif name == "Random forest":
            model = RandomForestClassifier(n_estimators=200, min_samples_leaf=50, random_state=seed)
        else:
            model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=100,
                                                   max_leaf_nodes=8, min_samples_leaf=200,
                                                   max_features=0.5, early_stopping=False,
                                                   random_state=seed)
        p = model.fit(x[train], y[train]).predict_proba(x[test])[:, 1]
    return held_out, name, weather, seed, p


def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    _, _, y, s = X.load()
    flood, viirs = s["flood"].to_numpy(), (s["source"] == "VIIRS").to_numpy()
    epochs = EPOCHS
    jobs = [(f, name, w, seed, epochs) for name in reversed(FITTED) for f in X.NAMES
            for w in (False, True) for seed in range(SEEDS if name != "Logistic regression" else 1)]
    key = lambda name, w: f"{name}, {'with' if w else 'no'} weather"          # noqa: E731
    score = {key(n, w): np.full((SEEDS if n != "Logistic regression" else 1, len(y)), np.nan)
             for n in FITTED for w in (False, True)}
    print(len(jobs), "fits", flush=True)
    with ProcessPoolExecutor(E.N_WORKERS) as pool:
        futures = [pool.submit(fit, *j) for j in jobs]
        for k, fut in enumerate(as_completed(futures), 1):
            f, name, w, seed, p = fut.result()
            score[key(name, w)][seed, flood == f] = p
            if k % 20 == 0:
                print(f"  {k}/{len(jobs)} fits", flush=True)
    clim = np.empty(len(y))
    for f in X.NAMES:
        t = flood == f
        clim[t] = history((f,))[s["cell_j"][t], s["cell_i"][t]]
    score = {CLIM: clim[None], **score}

    result, lines = {}, []
    for sensor, mask in (("VIIRS", viirs), ("S2", ~viirs)):
        res = result[sensor] = {}
        for f in [*X.NAMES, None]:
            rows = np.flatnonzero(mask & ((flood == f) if f else True))
            runs = {m: [(p[rows], flood[rows]) for p in v] for m, v in score.items()}
            point, boot = E.fold_auc_bootstrap(y[rows], runs, s["block"].to_numpy()[rows], 1, N_BOOT)

            def gap(a, b):
                return {"mean": point[a] - point[b], "ci95": E.interval(boot[a] - boot[b])}
            res[X.NAMES.get(f, "all")] = {
                "roc_auc": {m: {"mean": point[m], "ci95": E.interval(boot[m])} for m in score},
                "weather_effect": {n: gap(key(n, True), key(n, False)) for n in FITTED},
                "minus_climatology": {m: gap(m, CLIM) for m in score if m != CLIM}}
        lines.append(f"\nROC-AUC on the held-out Niger flood, {sensor} labels")
        lines.append(f"{'model':<34}" + "".join(f"{k:<22}" for k in res))
        for m in score:
            lines.append(f"{m:<34}" + "".join(
                f"{E.fmt(r['roc_auc'][m]['mean'], r['roc_auc'][m]['ci95']):<22}" for r in res.values()))
        for title, field in (("weather effect", "weather_effect"), ("minus climatology", "minus_climatology")):
            lines.append(f"  {title}")
            for m in res["all"][field]:
                lines.append(f"{m:<34}" + "".join(
                    f"{E.fmt_diff(r[field][m]['mean'], r[field][m]['ci95']):<22}" for r in res.values()))
    text = "\n".join(lines).strip()
    print(text)
    (X.DIR / "weather_experiment.json").write_text(json.dumps(result, indent=2))
    (X.DIR / "weather_experiment.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
