"""
discharge_experiment.py
=======================
Does river discharge tell a model WHEN a cell floods?  Niger, each of the five
floods left out in turn, VIIRS maps.

The samples of niger_data.py hold 200 flooded and 600 dry cells of every map, so
they cannot show that one date was wetter than another.  This script uses the
complete maps instead: for training, every observation of a cell that flooded at
least once in the training floods, and one in 20 of the others with weight 20;
for testing, all observed cells.

Models get flood history and distance to the river, and then also weather,
discharge, or both.  Discharge is the mean of the seven days up to the first day
of the map at four gauges on the Niger that have data for all five floods.

Two scores, per held-out flood:
  roc_auc  all observed cells and dates of the flood together
  timing   only cells that were flooded on some dates of the flood and dry on
           others: share of (flooded, dry) date pairs of the same cell in which
           the flooded date has the higher score.  A fixed map scores 0.5.
Intervals resample blocks of 10 x 10 cells.  They do not cover the small number
of dates per flood (3 to 15) or of floods.

Needs eo4flood_basins/Niger/River_Discharge/ (River_Discharge.zip of Niger.zip).
Outputs (clean_graphs/niger/): discharge_experiment.json, discharge_experiment.txt

Run after niger_data.py:  python discharge_experiment.py
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import data_prep as D
import experiment_common as E
import flood_experiment as X
import niger_data as N
from weather_experiment import history

GAUGES = {"1134850": "upstream of the box", "1234090": "in the box, north",
          "1234150": "in the box, middle", "1234201": "in the box, south"}
SEEDS, N_BOOT, OTHERS = 3, 2_000, 20
SETS = {"history": (False, False), "+ weather": (True, False),
        "+ discharge": (False, True), "+ both": (True, True)}
MODELS = ["Logistic regression", "Gradient boosting"]
FIELDS = X.DIR / "weather_fields.npz"


def discharge(dates, days=7):
    """Mean discharge of the ``days`` days up to each date, one column per gauge."""
    import xarray as xr
    out = []
    for g in GAUGES:
        path = next((N.ROOT / "River_Discharge" / "River_Discharge_mmMerged").glob(f"*_{g}_*.nc"))
        with xr.open_dataset(path) as ds:
            q = pd.Series(ds["Q"].values, pd.DatetimeIndex(ds["time"].values)).sort_index()
        # a gap is filled with the last value of the 10 days before it
        q = q.asfreq("D").ffill(limit=10).rolling(days, min_periods=1).mean()
        out.append(q.reindex(pd.DatetimeIndex(dates)).to_numpy())
    return np.stack(out, axis=1)


def weather_fields(dates):
    """(date, variable, lat, lon): seven-day rain; rain, three-day rain and soil
    moisture of the last day; and their seven-day means, as in weather_experiment.py."""
    if FIELDS.exists():
        return np.load(FIELDS)["fields"]
    import xarray as xr
    D.BASIN, D.SOIL_DIR, D.CACHE_DIR = "nigr", N.ROOT, X.DIR
    with xr.open_dataset(N.ROOT / "EO4FLOOD_Precipitation_CHIRPS_nigr.nc") as ds:
        lat, lon = ds["lat"].values.astype(float), ds["lon"].values.astype(float)
        js = np.flatnonzero((lat > N.LAT0 / 100 - 0.2) & (lat < N.LAT1 / 100 + 0.2))
        is_ = np.flatnonzero((lon > N.LON0 / 100 - 0.2) & (lon < N.LON1 / 100 + 0.2))
        rain = ds[["Precipitation"]].isel(latitude=slice(js[0], js[-1] + 1),
                                          longitude=slice(is_[0], is_[-1] + 1)).load()
        rain_dates = pd.DatetimeIndex(ds["time"].values)
    soil = D.load_soil_moisture_daily()
    lat_vec, lon_vec = (np.arange(N.LAT0, N.LAT1) + 0.5) / 100, (np.arange(N.LON0, N.LON1) + 0.5) / 100
    zero, out = np.zeros((len(lat_vec), len(lon_vec)), "f4"), []
    for d in dates:
        t, p = D.build_date_features(d.date(), rain, lat[js], lon[is_], rain_dates, *soil,
                                     zero, lat_vec, lon_vec)
        names = ("rain_1d", "rain_3d", "soil_moisture")
        out.append(np.stack([p["rain_7d"], *(t[n][-1] for n in names),
                             *(t[n].mean(axis=0) for n in names)]))
    out = np.stack(out).astype("f4")
    np.savez_compressed(FIELDS, fields=out)
    return out


def load():
    events = pd.read_csv(X.DIR / "events.csv", parse_dates=["date"])
    dates = list(events["date"][events["usable"] & (events["source"] == "VIIRS")])
    z = np.load(X.DIR / "dataset.npz")
    assert len(dates) == len(z["map_season"])
    return dates, z["map_flood"], z["map_dry"], z["map_season"], \
        dict(zip(z["distance_without"].tolist(), z["distance"]))


def rows_of(maps, flooded, dry, keep):
    """(map, lat index, lon index) of the observed cells of ``maps`` inside ``keep``."""
    k, j, i = np.nonzero((flooded[maps] | dry[maps]) & keep)
    return maps[k], j, i


def table(m, j, i, hist, dist, fields, q, weather, river):
    """Model inputs.  ``hist`` gives the history map that is valid for each map."""
    from scipy.ndimage import uniform_filter
    point, around = np.empty(len(m), "f4"), np.empty(len(m), "f4")
    for k in np.unique(m):
        r, h = m == k, hist(k)
        point[r], around[r] = h[j[r], i[r]], uniform_filter(h, 5)[j[r], i[r]]
    cols = [point, around, np.log1p(dist[j, i])]
    if weather:
        cols += list(fields[m, :, j, i].T)
    if river:
        cols += list(q[m].T)
    return np.stack(cols, axis=1).astype("f4")


def fit(held_out, name, inputs, seed):
    """Scores of all observed cells of the held-out flood."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    dates, flooded, dry, season, dist = load()
    fields, q = np.load(FIELDS)["fields"], discharge(dates)
    train, test = np.flatnonzero(season != held_out), np.flatnonzero(season == held_out)
    active = flooded[train].any(axis=0)
    m, j, i = rows_of(train, flooded, dry, active)
    m2, j2, i2 = rows_of(train, flooded, dry, ~active)
    pick = np.random.default_rng(seed).random(len(m2)) < 1 / OTHERS
    w = np.r_[np.ones(len(m)), np.full(pick.sum(), float(OTHERS))]
    m, j, i = np.r_[m, m2[pick]], np.r_[j, j2[pick]], np.r_[i, i2[pick]]
    args = dist[held_out], fields, q, *SETS[inputs]
    x = table(m, j, i, lambda k: history(tuple(sorted({held_out, int(season[k])}))), *args)
    if name == "Logistic regression":
        scale = StandardScaler().fit(x, sample_weight=w)
        model = LogisticRegression(max_iter=2000)
    else:
        scale = None
        model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=100, max_leaf_nodes=8,
                                               min_samples_leaf=200, max_features=0.5,
                                               early_stopping=False, random_state=seed)
    t = rows_of(test, flooded, dry, np.ones_like(active))
    xt = table(*t, lambda k: history((held_out,)), *args)
    if scale is not None:
        x, xt = scale.transform(x), scale.transform(xt)
    model.fit(x, flooded[m, j, i], sample_weight=w)
    return held_out, name, inputs, seed, model.decision_function(xt).astype("f4")


def timing_pairs(y, score, cell, n_cells):
    """Per cell: (concordant pairs, pairs) of its flooded and dry dates; ties count half."""
    good, total = np.zeros(n_cells), np.zeros(n_cells)
    order = np.argsort(cell, kind="stable")
    y, score, cell = y[order], score[order], cell[order]
    edges = np.r_[0, np.flatnonzero(np.diff(cell)) + 1, len(cell)]
    for a, b in zip(edges[:-1], edges[1:]):
        wet, dry = score[a:b][y[a:b]], score[a:b][~y[a:b]]
        if len(wet) and len(dry):
            d = wet[:, None] - dry[None]
            good[cell[a]], total[cell[a]] = (d > 0).sum() + (d == 0).sum() / 2, d.size
    return good, total


def block_counts(y, score, block, n_blocks, bins=2000):
    """Flooded and dry rows per block and score bin, from low to high score."""
    edges = np.unique(np.quantile(score, np.linspace(0, 1, bins + 1)[1:-1]))
    k = np.searchsorted(edges, score, side="right")
    size = len(edges) + 1
    return [np.bincount(block[s] * size + k[s], minlength=n_blocks * size)
            .reshape(n_blocks, size).astype("f4") for s in (y, ~y)]


def auc_of_counts(wet, dry):
    """ROC-AUC per row of binned counts."""
    below = np.cumsum(dry, axis=1) - dry
    return (wet * (below + dry / 2)).sum(1) / (wet.sum(1) * dry.sum(1))


def main():
    dates, flooded, dry, season, _ = load()
    fields, q = weather_fields(dates), discharge(dates)
    if not np.isfinite(q).all():
        raise SystemExit("a gauge has no data for one of the maps")
    jobs = [(f, name, inputs, seed) for name in reversed(MODELS) for f in X.NAMES for inputs in SETS
            for seed in range(SEEDS)]
    print(len(jobs), "fits", flush=True)
    with ProcessPoolExecutor(min(4, E.N_WORKERS)) as pool:
        fitted = {}
        for k, r in enumerate(pool.map(fit, *zip(*jobs)), 1):
            fitted[r[:4]] = r[4]
            if k % 20 == 0:
                print(f"  {k}/{len(jobs)} fits", flush=True)

    nj, ni = flooded.shape[1:]
    grid_j, grid_i = np.divmod(np.arange(nj * ni), ni)
    cell_block = grid_j // E.SPACE_BLOCK * (ni // E.SPACE_BLOCK + 1) + grid_i // E.SPACE_BLOCK
    n_blocks = cell_block.max() + 1
    weights = np.random.default_rng(0).multinomial(
        n_blocks, np.full(n_blocks, 1 / n_blocks), N_BOOT).astype("f4")
    result, boots = {}, {}
    for f, label in X.NAMES.items():
        m, j, i = rows_of(np.flatnonzero(season == f), flooded, dry, np.ones((nj, ni), bool))
        y, cell = flooded[m, j, i], j * ni + i
        scores = {"Climatology": [history((f,))[j, i]], "Rain, 7 days": [fields[m, 0, j, i]],
                  "Soil moisture": [fields[m, 3, j, i]], "Discharge, Niamey reach": [q[m, 2]]}
        for name in MODELS:
            for s in SETS:
                scores[f"{name}: {s}"] = [fitted[f, name, s, k] for k in range(SEEDS)]
        res = result[label] = {"maps": int((season == f).sum()), "n": len(y), "flooded": int(y.sum())}
        for metric in ("timing", "roc_auc"):
            res[metric] = {}
            for name, runs in scores.items():
                point, boot = [], []
                for p in runs:
                    if metric == "timing":
                        good, total = timing_pairs(y, p, cell, nj * ni)
                        res["changing_cells"], res["pairs"] = int((total > 0).sum()), int(total.sum())
                        g, t = (np.bincount(cell_block, v, n_blocks) for v in (good, total))
                        point.append(g.sum() / t.sum())
                        boot.append((weights @ g) / (weights @ t))
                    else:
                        wet, dr = block_counts(y, p, cell_block[cell], n_blocks)
                        point.append(auc_of_counts(wet.sum(0)[None], dr.sum(0)[None])[0])
                        boot.append(auc_of_counts(weights @ wet, weights @ dr))
                boots[label, metric, name] = np.mean(point), np.mean(boot, axis=0)
        print(f"  scored {label}", flush=True)
    names = list(scores)
    for metric in ("timing", "roc_auc"):
        for name in names:
            boots["mean", metric, name] = tuple(
                np.mean([boots[lab, metric, name][k] for lab in X.NAMES.values()], axis=0) for k in (0, 1))
    result["mean"] = {"timing": {}, "roc_auc": {}}
    lines = []
    for metric in ("timing", "roc_auc"):
        for lab, res in result.items():
            res[metric] = {n: {"mean": float(boots[lab, metric, n][0]),
                               "ci95": E.interval(boots[lab, metric, n][1])} for n in names}
            res[f"{metric}_gain"] = {}
            for name in MODELS:
                for s in list(SETS)[1:]:
                    a, b = boots[lab, metric, f"{name}: {s}"], boots[lab, metric, f"{name}: history"]
                    res[f"{metric}_gain"][f"{name}: {s}"] = {"mean": float(a[0] - b[0]),
                                                             "ci95": E.interval(a[1] - b[1])}
        lines.append(f"\n{metric}" + (" (same cell, flooded against dry date; 0.5 = no skill)"
                                      if metric == "timing" else " (all observed cells and dates)"))
        lines.append(f"{'':<36}" + "".join(f"{k:<22}" for k in result))
        for n in names:
            lines.append(f"{n:<36}" + "".join(
                f"{E.fmt(r[metric][n]['mean'], r[metric][n]['ci95']):<22}" for r in result.values()))
        lines.append("  gain over history")
        for n in result["mean"][f"{metric}_gain"]:
            lines.append(f"{n:<36}" + "".join(
                f"{E.fmt_diff(r[f'{metric}_gain'][n]['mean'], r[f'{metric}_gain'][n]['ci95']):<22}"
                for r in result.values()))
    head = "Maps / changing cells / pairs: " + "; ".join(
        f"{k}: {r['maps']} / {r['changing_cells']:,} / {r['pairs']:,}"
        for k, r in result.items() if k != "mean")
    text = "\n".join([head, *lines])
    print(text)
    (X.DIR / "discharge_experiment.json").write_text(json.dumps(result, indent=2))
    (X.DIR / "discharge_experiment.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
