"""
sensor_experiment.py
====================
Does the conclusion depend on which satellite supplies the flood labels?

1. Agreement   cells that two sensors labelled on the same date
2. Label swap  the same predictions on the same cells, scored once with each
               sensor's labels; only the labels differ
3. Train/test  models trained on one sensor's 2020 labels and tested on each
               sensor's 2024 labels.  Sentinel-1 has few 2020 samples, so VIIRS
               is also subsampled to the same number; all training sets get the
               same number of gradient steps.

Part 2 uses the ten seeds of seed_experiment.py (models trained on both
sensors).  Intervals resample spatial blocks: a sensor pair shares one date, so
dates cannot be resampled.  A VIIRS file name carries two dates and the first is
used here; if the product covers several days, part of the disagreement is a
difference in timing and not in detection.

Outputs (clean_graphs/ml_models/): sensor_experiment.json, sensor_experiment.txt

Run after main.py and seed_experiment.py::

    python sensor_experiment.py
"""

from __future__ import annotations

import json

import numpy as np

import experiment_common as E

SEEDS = 10
N_BOOT = 5_000
HYBRID = "CNN-LSTM (hybrid)"


def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    observed = (a == b).mean()
    chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((observed - chance) / (1 - chance)) if chance < 1 else float("nan")


def matched_rows(samples, sensor_a, sensor_b, date=None):
    """Row indices (a, b) of the cells both sensors labelled on one date."""
    s = samples.reset_index(names="row")
    if date is not None:
        s = s[s["date"] == date]
    m = s[s["source"] == sensor_a].merge(s[s["source"] == sensor_b],
                                         on=["date", "cell_j", "cell_i"], suffixes=("_a", "_b"))
    return m["row_a"].to_numpy(), m["row_b"].to_numpy()


def agreement(samples, y):
    out = []
    for a, b in (("S1", "VIIRS"), ("S2", "VIIRS")):
        ra, _ = matched_rows(samples, a, b)
        if not len(ra):                          # the two sensors share no date
            continue
        for date in [*sorted(samples["date"].iloc[ra].unique()), None]:
            ia, ib = matched_rows(samples, a, b, date)
            ya, yb = y[ia].astype(int), y[ib].astype(int)
            out.append({"pair": f"{a} vs {b}", "date": date or "all", "n": len(ia),
                        "both_dry": int(((ya == 0) & (yb == 0)).sum()),
                        "both_flood": int(((ya == 1) & (yb == 1)).sum()),
                        f"only_{b}_flood": int(((ya == 0) & (yb == 1)).sum()),
                        "only_other_flood": int(((ya == 1) & (yb == 0)).sum()),
                        "conflict": float((ya != yb).mean()), "kappa": cohen_kappa(ya, yb)})
    return out


def score(y, scores_by_model, blocks):
    """ROC-AUC with interval per model, and the difference hybrid - model."""
    runs = {m: [(np.asarray(s), np.zeros(len(y), int)) for s in r]
            for m, r in scores_by_model.items()}
    point, boot = E.fold_auc_bootstrap(y, runs, blocks, 1, N_BOOT)
    return {m: {"roc_auc": point[m], "ci95": E.interval(boot[m]),
                "hybrid_minus_model": point[HYBRID] - point[m],
                "hybrid_minus_model_ci95": E.interval(boot[HYBRID] - boot[m])}
            for m in runs}


def seed_scores(samples, y):
    """Predictions of the main protocol (ten seeds) and of the fixed baselines."""
    from evaluate_model import fit_baselines
    saved = np.load(E.C.MODEL_DIR / "seed_predictions.npz")
    data = np.load(E.C.DATA_DIR / "dataset.npz")
    fixed, _, _ = fit_baselines(data["spatial"], data["temporal"], y, data["train_mask"], samples)
    scores = {name: list(saved[kind]) for kind, name in E.NEURAL.items()}
    for name in E.CLASSICAL:
        scores[name] = list(saved["forest"]) if name == "Random forest" else [fixed[name]]
    return scores


def main():
    _, _, y, samples = E.load()
    blocks = samples["block"].to_numpy()
    source, year = samples["source"].to_numpy(), samples["year"].to_numpy()
    result = {"agreement": agreement(samples, y)}
    lines = ["1. Cells labelled by two sensors on the same date",
             f"{'pair':<13}{'date':<12}{'n':>6}{'both dry':>10}{'both flood':>12}"
             f"{'VIIRS only':>12}{'other only':>12}{'conflict':>10}{'kappa':>8}"]
    for r in result["agreement"]:
        lines.append(f"{r['pair']:<13}{r['date']:<12}{r['n']:>6}{r['both_dry']:>10}"
                     f"{r['both_flood']:>12}{r['only_VIIRS_flood']:>12}{r['only_other_flood']:>12}"
                     f"{r['conflict']:>10.1%}{r['kappa']:>8.2f}")

    # ---- 2. label swap ---------------------------------------------------
    scores = seed_scores(samples, y)
    result["label_swap"] = {}
    for other, date in (("S1", "2024-10-08"),):      # S2 and VIIRS share no such date
        ia, ib = matched_rows(samples, other, "VIIRS", date)
        for name, runs in scores.items():
            assert all(np.allclose(r[ia], r[ib], atol=1e-6) for r in runs), name
        entry = {}
        for sensor, rows in ((other, ia), ("VIIRS", ib)):
            entry[sensor] = {"n": len(rows), "flood_fraction": float(y[rows].mean()),
                             "models": score(y[rows], {m: [r[rows] for r in runs]
                                                       for m, runs in scores.items()}, blocks[rows])}
        result["label_swap"][f"{other} vs VIIRS {date}"] = entry
        lines.append(f"\n2. Same predictions, same {len(ia)} cells, {date}: ROC-AUC by label source")
        lines.append(f"{'model':<22}" + "".join(
            f"{s + ' labels (' + format(v['flood_fraction'], '.0%') + ' flood)':<30}"
            for s, v in entry.items()))
        for m in E.MODELS:
            lines.append(f"{m:<22}" + "".join(
                f"{E.fmt(v['models'][m]['roc_auc'], v['models'][m]['ci95']):<30}"
                for v in entry.values()))

    # ---- 3. train sensor x test sensor -------------------------------------
    epochs = E.epoch_counts()
    s1 = np.flatnonzero((source == "S1") & (year == 2020))
    viirs = np.flatnonzero((source == "VIIRS") & (year == 2020))
    both = np.sort(np.r_[s1, viirs])
    test = np.flatnonzero(year == 2024)
    trains = {"S1": lambda r: s1,
              "VIIRS, same n": lambda r: np.sort(r.choice(viirs, len(s1), replace=False)),
              "VIIRS": lambda r: viirs, "S1 + VIIRS": lambda r: both}
    jobs = []
    for name, pick in trains.items():
        for seed in range(SEEDS):
            idx = pick(np.random.default_rng(2000 + seed))
            for group in (*E.NEURAL, "classical"):
                steps = round(epochs[group] * len(both) / len(idx)) if group in epochs else None
                jobs.append(((name, seed), group, idx, test, seed, steps))
    print(f"{len(jobs)} fits", flush=True)
    preds = {(t, m): [None] * SEEDS for t in trains for m in E.MODELS}
    for (name, seed), _, out in E.run_jobs(jobs):
        for m, p in out.items():
            preds[name, m][seed] = p

    tests = {s: source[test] == s for s in ("S1", "VIIRS", "S2")}
    result["train_test"] = {}
    for sensor, mask in tests.items():
        rows = test[mask]
        lines.append(f"\n3. Tested on {sensor} labels, 2024 (n={len(rows):,}, "
                     f"{y[rows].mean():.0%} flood): ROC-AUC by training labels")
        lines.append(f"{'model':<22}" + "".join(f"{t + ' (' + str(len(p(np.random.default_rng(0)))) + ')':<22}"
                                                for t, p in trains.items()))
        res = {t: score(y[rows], {m: [r[mask] for r in preds[t, m]] for m in E.MODELS},
                        blocks[rows]) for t in trains}
        result["train_test"][sensor] = res
        for m in E.MODELS:
            lines.append(f"{m:<22}" + "".join(
                f"{E.fmt(res[t][m]['roc_auc'], res[t][m]['ci95']):<22}" for t in trains))
        lines.append("hybrid - climatology  " + "".join(
            f"{E.fmt_diff(res[t]['Climatology']['hybrid_minus_model'], res[t]['Climatology']['hybrid_minus_model_ci95']):<22}"
            for t in trains))

    text = "\n".join(lines)
    print("\n" + text)
    (E.C.MODEL_DIR / "sensor_experiment.json").write_text(json.dumps(result, indent=2))
    (E.C.MODEL_DIR / "sensor_experiment.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
