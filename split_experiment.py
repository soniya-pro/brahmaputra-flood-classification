"""
split_experiment.py
===================
How much does the reported score depend on the way the data are split?

The Sentinel-1 and VIIRS samples of both floods (2020 and 2024) are split in
five ways.  Every sample is scored exactly once per repeat, by a model that did
not see it, so all designs are evaluated on the same samples.

    random         individual samples
    date           whole observation dates (both floods stay in training)
    space          blocks of 10 x 10 cells
    event          train on one flood, test on the other
    event+space    train on one flood, test on the other in unseen blocks

The first four use two folds, so each trains on about half of the samples and
the designs differ in what is held out, not in the amount of data.
event+space trains on about a quarter.  The usual five-fold versions of the
first three are run as well ("5-fold"), and train on about 80 %.

ROC-AUC is computed within folds and separately for each flood.  Intervals
resample dates (blocks of three) and spatial blocks, see seed_experiment.py.

Outputs (clean_graphs/ml_models/): split_experiment.json, split_experiment.txt

Run after main.py::

    python split_experiment.py
"""

from __future__ import annotations

import json

import numpy as np

import experiment_common as E

REPEATS_2FOLD = 5
REPEATS_5FOLD = 2
N_BOOT = 5_000


def _halves(values, k, rng):
    """Assign each distinct value to one of k folds of near-equal count."""
    values = rng.permutation(np.unique(values))
    return {v: i % k for i, v in enumerate(values)}


def make_folds(design, samples, pool, k, rng):
    """[(train row indices, test row indices)] covering ``pool`` once."""
    sub = samples.loc[pool]
    if design == "random":
        fold = rng.permutation(np.arange(len(pool)) % k)
    elif design == "date":
        # within each flood, so that both floods are in every training set
        maps = {yr: _halves(g["date"], k, rng) for yr, g in sub.groupby("year")}
        fold = np.array([maps[yr][d] for yr, d in zip(sub["year"], sub["date"])])
    elif design == "space":
        m = _halves(sub["block"], k, rng)
        fold = sub["block"].map(m).to_numpy()
    elif design == "event":
        fold = (sub["year"] == 2024).to_numpy().astype(int)
    elif design == "event+space":
        half = sub["block"].map(_halves(sub["block"], 2, rng)).to_numpy()
        event = (sub["year"] == 2024).to_numpy().astype(int)
        return [(pool[(event != e) & (half != h)], pool[(event == e) & (half == h)])
                for e in (0, 1) for h in (0, 1)]
    else:
        raise ValueError(design)
    return [(pool[fold != f], pool[fold == f]) for f in np.unique(fold)]


def main():
    _, _, y, samples = E.load()
    pool = np.flatnonzero((samples["source"] != "S2").to_numpy())
    epochs = E.epoch_counts()
    plans = {d: (d, 2, REPEATS_2FOLD) for d in ("random", "date", "space", "event", "event+space")}
    plans.update({f"{d} 5-fold": (d, 5, REPEATS_5FOLD) for d in ("random", "date", "space")})

    jobs, fold_of, train_size = [], {}, {}
    for label, (design, k, repeats) in plans.items():
        sizes = []
        for rep in range(repeats):
            folds = make_folds(design, samples, pool, k, np.random.default_rng(1000 + rep))
            fold_of[label, rep] = np.full(len(y), -1)
            for f, (train, test) in enumerate(folds):
                fold_of[label, rep][test] = f
                sizes.append(len(train))
                for group in (*E.NEURAL, "classical"):
                    jobs.append(((label, rep), group, train, test, rep, epochs.get(group)))
        train_size[label] = int(np.mean(sizes))
    print(f"{len(jobs)} fits, epochs {epochs}", flush=True)

    scores = {(label, rep, m): np.full(len(y), np.nan)
              for (label, rep) in fold_of for m in E.MODELS}
    for (label, rep), test, out in E.run_jobs(jobs):
        for model, p in out.items():
            scores[label, rep, model][test] = p
    assert all(np.isfinite(s[pool]).all() for s in scores.values())

    result = {"epochs": epochs, "repeats": {p: v[2] for p, v in plans.items()},
              "mean_train_size": train_size, "floods": {}}
    lines = []
    for year in (2020, 2024):
        rows = pool[samples["year"].to_numpy()[pool] == year]
        runs = {(label, m): [(scores[label, r, m][rows], fold_of[label, r][rows])
                             for r in range(plans[label][2])]
                for label in plans for m in E.MODELS}
        point, boots = None, {}
        for scheme, groups, block in (("dates", samples["date"], 3), ("space", samples["block"], 1)):
            point, boots[scheme] = E.fold_auc_bootstrap(
                y[rows], runs, groups.to_numpy()[rows], block, N_BOOT)
        flood = {"n": len(rows), "roc_auc": {}, "minus_event": {}}
        for label in plans:
            flood["roc_auc"][label] = {m: {
                "mean": point[label, m],
                **{f"ci95_{s}": E.interval(boots[s][label, m]) for s in boots}} for m in E.MODELS}
            if label != "event":
                flood["minus_event"][label] = {m: {
                    "mean": point[label, m] - point["event", m],
                    **{f"ci95_{s}": E.interval(boots[s][label, m] - boots[s]["event", m])
                       for s in boots}} for m in E.MODELS}
        result["floods"][str(year)] = flood

        lines.append(f"\nROC-AUC on the {year} flood (n={len(rows):,})")
        lines.append(f"{'split':<15}{'train n':>8}" + "".join(f"{m[:12]:>13}" for m in E.MODELS))
        for label in plans:
            lines.append(f"{label:<15}{train_size[label]:>8,}" + "".join(
                f"{point[label, m]:>13.3f}" for m in E.MODELS))
        lines.append(f"\nHybrid: score under each split minus the event split, {year}")
        for label, d in flood["minus_event"].items():
            h = d[E.MODELS[0]]
            lines.append(f"  {label:<15} {h['mean']:+.3f}"
                         + "".join(f"   {s} [{h[f'ci95_{s}'][0]:+.3f}, {h[f'ci95_{s}'][1]:+.3f}]"
                                   for s in boots))
    text = "\n".join(lines).lstrip()
    print("\n" + text)
    (E.C.MODEL_DIR / "split_experiment.json").write_text(json.dumps(result, indent=2))
    (E.C.MODEL_DIR / "split_experiment.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
