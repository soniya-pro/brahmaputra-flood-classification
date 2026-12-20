"""
discharge_checks.py
===================
Do the timing scores of discharge_experiment.py hold up?  The checks were
chosen after its results were known, and all of them are reported.

Training is the same as there.  Only the test dates or the inputs change:

  main          the maps of discharge_experiment.py (3 to 15 per flood)
  all windows   every VIIRS map of the flood (11 to 71; one starts every day and
                covers five days).  Only pairs at least five days apart count, so
                the two maps of a pair share no day.
  Sentinel-2    labels of the other sensor, on its own dates (2 to 4 per flood)
  rain only     all windows; weather without soil moisture, which SMAP did not
                deliver from 6 August to 22 September 2022
  late window   all windows; discharge up to the last day of the map, not the first

Outputs (clean_graphs/niger/): discharge_checks.json, discharge_checks.txt

Run after discharge_experiment.py:  python discharge_checks.py
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import discharge_experiment as Q
import experiment_common as E
import flood_experiment as X
import niger_data as N
from weather_experiment import history

CACHE = X.DIR / "all_windows.npz"
RAIN_COLUMNS = [0, 1, 2, 4, 5]                  # weather fields without soil moisture
# name: (weather columns, discharge, days added to the end of its window)
SETS = {"weather": (range(7), False, 0), "discharge": ([], True, 0), "both": (range(7), True, 0),
        "rain": (RAIN_COLUMNS, False, 0), "rain + discharge": (RAIN_COLUMNS, True, 0),
        "late discharge": ([], True, 4), "both, late discharge": (range(7), True, 4)}
CHECKS = {"main": ["weather", "discharge", "both"],
          "all windows": ["weather", "discharge", "both"],
          "Sentinel-2": ["weather", "discharge", "both"],
          "rain only": ["rain", "rain + discharge"],
          "late window": ["late discharge", "both, late discharge"]}


def label_window(path):
    return N.label_map(path, "VIIRS", None)[:2]


def all_maps():
    """Every readable VIIRS window and the usable Sentinel-2 maps, with weather."""
    if not CACHE.exists():
        files = {re.search(r"nigr_(\d{8})_", p.name)[1]: p
                 for p in sorted((N.ROOT / "From VIIRS").rglob("*.tif"))}
        days = [d for d in sorted(files) if d not in N.UNREADABLE]
        with ProcessPoolExecutor(4) as pool:
            labels = list(pool.map(label_window, [files[d] for d in days], chunksize=4))
        flooded, dry = (np.stack([x[k] for x in labels]) for k in (0, 1))
        dates, source = [pd.Timestamp(d) for d in days], ["VIIRS"] * len(days)
        events, old = pd.read_csv(X.DIR / "events.csv", parse_dates=["date"]), np.load(X.DIR / "label_maps.npz")
        s2 = np.flatnonzero(events["usable"] & (events["source"] == "S2"))
        dates += list(events["date"].iloc[s2])
        source += ["S2"] * len(s2)
        keep = (flooded.sum((1, 2)) >= 20) & (dry.sum((1, 2)) >= 20)
        keep = np.r_[keep, np.ones(len(s2), bool)]
        flooded, dry = np.r_[flooded, old["flooded"][s2]], np.r_[dry, old["dry"][s2]]
        dates = pd.DatetimeIndex(dates)[keep]
        fields, Q.FIELDS = Q.FIELDS, X.DIR / "all_windows_weather.npz"
        try:
            weather = Q.weather_fields(list(dates))
        finally:
            Q.FIELDS = fields
        np.savez_compressed(CACHE, flooded=flooded[keep], dry=dry[keep], weather=weather,
                            dates=dates.values, source=np.array(source)[keep],
                            season=np.array([N.flood_of(d) for d in dates]))
    z = np.load(CACHE)
    return {k: z[k] for k in z.files}


def test_rows(a, season):
    """Observations of the cells that change state within the flood, per sensor."""
    out = []
    for source in ("VIIRS", "S2"):
        maps = np.flatnonzero((a["season"] == season) & (a["source"] == source))
        change = a["flooded"][maps].any(0) & a["dry"][maps].any(0)
        out.append(Q.rows_of(maps, a["flooded"], a["dry"], change))
    return [np.concatenate(v) for v in zip(*out)]


def table(m, j, i, hist, dist, weather, q, columns, river):
    x = Q.table(m, j, i, hist, dist, weather[:, list(columns)] if len(columns) else weather,
                q, len(columns) > 0, river)
    return x


def fit(held_out, name, inputs, seed):
    """Scores of test_rows(held_out); the training rows are those of Q.fit."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    columns, river, late = SETS[inputs]
    dates, flooded, dry, season, dist = Q.load()
    shift = pd.Timedelta(days=late)
    q = Q.discharge([d + shift for d in dates])
    fields = np.load(Q.FIELDS)["fields"]
    train = np.flatnonzero(season != held_out)
    active = flooded[train].any(axis=0)
    m, j, i = Q.rows_of(train, flooded, dry, active)
    m2, j2, i2 = Q.rows_of(train, flooded, dry, ~active)
    pick = np.random.default_rng(seed).random(len(m2)) < 1 / Q.OTHERS
    w = np.r_[np.ones(len(m)), np.full(pick.sum(), float(Q.OTHERS))]
    m, j, i = np.r_[m, m2[pick]], np.r_[j, j2[pick]], np.r_[i, i2[pick]]
    x = table(m, j, i, lambda k: history(tuple(sorted({held_out, int(season[k])}))),
              dist[held_out], fields, q, columns, river)
    a = all_maps()
    qa = Q.discharge([pd.Timestamp(d) + shift for d in a["dates"]])
    xt = table(*test_rows(a, held_out), lambda k: history((held_out,)), dist[held_out],
               a["weather"], qa, columns, river)
    if name == "Logistic regression":
        scale = StandardScaler().fit(x, sample_weight=w)
        x, xt, model = scale.transform(x), scale.transform(xt), LogisticRegression(max_iter=2000)
    else:
        model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=100, max_leaf_nodes=8,
                                               min_samples_leaf=200, max_features=0.5,
                                               early_stopping=False, random_state=seed)
    model.fit(x, flooded[m, j, i], sample_weight=w)
    return held_out, name, inputs, seed, model.decision_function(xt).astype("f4")


def pairs(y, score, cell, day, n_cells, apart):
    """Per cell: (concordant pairs, pairs) of flooded and dry dates ``apart`` days or more apart."""
    good, total = np.zeros(n_cells), np.zeros(n_cells)
    order = np.argsort(cell, kind="stable")
    y, score, cell, day = y[order], score[order], cell[order], day[order]
    edges = np.r_[0, np.flatnonzero(np.diff(cell)) + 1, len(cell)]
    for a, b in zip(edges[:-1], edges[1:]):
        wet = y[a:b]
        if wet.any() and not wet.all():
            s, t = score[a:b], day[a:b]
            ok = np.abs(t[wet][:, None] - t[~wet][None]) >= apart
            d = s[wet][:, None] - s[~wet][None]
            good[cell[a]], total[cell[a]] = ((d > 0) & ok).sum() + ((d == 0) & ok).sum() / 2, ok.sum()
    return good, total


def main():
    a = all_maps()
    day = (a["dates"] - np.datetime64("2016-01-01")).astype("timedelta64[D]").astype(int)
    main_days = {int((d - pd.Timestamp("2016-01-01")).days) for d in Q.load()[0]}
    jobs = [(f, name, s, seed) for name in reversed(Q.MODELS) for f in X.NAMES for s in SETS
            for seed in range(Q.SEEDS)]
    print(len(jobs), "fits", flush=True)
    with ProcessPoolExecutor(min(4, E.N_WORKERS)) as pool:
        fitted = {}
        for k, r in enumerate(pool.map(fit, *zip(*jobs)), 1):
            fitted[r[:4]] = r[4]
            if k % 40 == 0:
                print(f"  {k}/{len(jobs)} fits", flush=True)
    nj, ni = a["flooded"].shape[1:]
    gj, gi = np.divmod(np.arange(nj * ni), ni)
    block = gj // E.SPACE_BLOCK * (ni // E.SPACE_BLOCK + 1) + gi // E.SPACE_BLOCK
    n_blocks = block.max() + 1
    weights = np.random.default_rng(0).multinomial(n_blocks, np.full(n_blocks, 1 / n_blocks), Q.N_BOOT)
    result, boots = {}, {}
    for check, sets in CHECKS.items():
        res = result[check] = {"timing": {}, "maps": {}, "changing_cells": {}}
        for f, label in X.NAMES.items():
            m, j, i = test_rows(a, f)
            use = (a["source"][m] == ("S2" if check == "Sentinel-2" else "VIIRS"))
            if check == "main":
                use &= np.isin(day[m], list(main_days))
            apart = 1 if check in ("main", "Sentinel-2") else N.WINDOW
            m, j, i = m[use], j[use], i[use]
            y, cell = a["flooded"][m, j, i], j * ni + i
            res["maps"][label] = len(np.unique(m))
            scores = {"Discharge alone (Niamey)": [Q.discharge(a["dates"])[m, 2]]}
            for name in Q.MODELS:
                for s in sets:
                    scores[f"{name}: {s}"] = [fitted[f, name, s, k][use] for k in range(Q.SEEDS)]
            for name, runs in scores.items():
                point, boot = [], []
                for p in runs:
                    good, total = pairs(y, p, cell, day[m], nj * ni, apart)
                    res["changing_cells"][label] = int((total > 0).sum())
                    g, t = (np.bincount(block, v, n_blocks) for v in (good, total))
                    point.append(g.sum() / t.sum())
                    with np.errstate(invalid="ignore"):
                        boot.append((weights @ g) / (weights @ t))
                boots[name, label] = np.mean(point), np.mean(boot, axis=0)
        for name in scores:
            each = [boots[name, lab] for lab in X.NAMES.values()]
            rest = [e for e, lab in zip(each, X.NAMES.values()) if lab != "2022"]
            res["timing"][name] = {
                **{lab: {"mean": float(e[0]), "ci95": [float(v) for v in np.nanpercentile(e[1], [2.5, 97.5])]}
                   for lab, e in zip(X.NAMES.values(), each)},
                **{key: {"mean": float(np.mean([e[0] for e in g])),
                         "ci95": [float(v) for v in np.nanpercentile(np.mean([e[1] for e in g], axis=0), [2.5, 97.5])]}
                   for key, g in (("mean", each), ("mean without 2022", rest))}}
    lines = []
    for check, res in result.items():
        lines.append(f"\n{check}: maps " + ", ".join(map(str, res["maps"].values())) +
                     "; changing cells " + ", ".join(f"{v:,}" for v in res["changing_cells"].values()))
        columns = list(next(iter(res["timing"].values())))
        lines.append(f"{'':<44}" + "".join(f"{c:<22}" for c in columns))
        lines += [f"{n:<44}" + "".join(f"{E.fmt(v[c]['mean'], v[c]['ci95']):<22}" for c in columns)
                  for n, v in res["timing"].items()]
    text = "Timing score (0.5 = no skill)\n" + "\n".join(lines)
    print(text)
    (X.DIR / "discharge_checks.json").write_text(json.dumps(result, indent=2))
    (X.DIR / "discharge_checks.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
