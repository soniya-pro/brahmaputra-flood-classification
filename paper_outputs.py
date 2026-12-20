"""
paper_outputs.py
================
Builds every table and figure of the paper from the stored experiment results.
Nothing is fitted here, so it runs in seconds.

Inputs  : clean_graphs/ml_dataset/samples.csv and, in clean_graphs/ml_models/,
          seed_experiment.json, seed_predictions.npz, tuned_baselines.json,
          split_experiment.json, sensor_experiment.json; and
          clean_graphs/niger/flood_experiment.json, weather_experiment.json
          discharge_experiment.json and discharge_checks.json
Outputs : paper/tables/*.csv, paper/figures/*.png (600 dpi) and *.pdf

Run after main.py, seed_experiment.py, tune_baselines.py, split_experiment.py,
sensor_experiment.py, niger_data.py, flood_experiment.py,
weather_experiment.py, discharge_experiment.py and discharge_checks.py::

    python paper_outputs.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
import numpy as np                                       # noqa: E402
import pandas as pd                                      # noqa: E402
from matplotlib.colors import LinearSegmentedColormap    # noqa: E402

BASE = Path(__file__).resolve().parent
MODELS = BASE / "clean_graphs" / "ml_models"
TABLES = BASE / "paper" / "tables"
FIGURES = BASE / "paper" / "figures"

HYBRID, CLIM, DIST = "CNN-LSTM (hybrid)", "Climatology", "Distance only"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
COLOUR = {HYBRID: BLUE, CLIM: ORANGE, DIST: AQUA}
MARKER = {HYBRID: "o", CLIM: "s", DIST: "^"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42})


def load(name):
    return json.loads((MODELS / f"{name}.json").read_text())


def ci(pair, signed=False):
    return ("[{:+.3f}, {:+.3f}]" if signed else "[{:.3f}, {:.3f}]").format(*pair)


def save_table(name, rows):
    pd.DataFrame(rows).to_csv(TABLES / f"{name}.csv", index=False)
    print(f"  table  {name}.csv ({len(rows)} rows)")


def save_figure(name, fig):
    fig.savefig(FIGURES / f"{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02,
                metadata={"CreationDate": None})
    plt.close(fig)
    print(f"  figure {name}.png / .pdf")


# ---------------------------------------------------------------- tables ----
def table_data(samples):
    rows = []
    for (year, source), g in samples.groupby(["year", "source"]):
        rows.append({"flood": year, "sensor": source, "dates": g["date"].nunique(),
                     "cells": len(g[["cell_j", "cell_i"]].drop_duplicates()),
                     "samples": len(g), "flooded_percent": round(100 * g["label"].mean(), 1)})
    save_table("table1_samples", rows)


def table_models(seed, tuned):
    for split in ("test", "external"):
        rows = []
        for name, r in seed["splits"][split]["models"].items():
            diff = r.get("hybrid_minus_model")
            row = {"model": name, "ROC-AUC": round(r["roc_auc"]["mean"], 3),
                   "seed SD": None if r["roc_auc"]["sd"] is None else round(r["roc_auc"]["sd"], 3)}
            for scheme, pair in r["roc_auc_ci95"].items():
                row[f"95% CI ({scheme})"] = ci(pair)
            row |= {"PR-AUC": round(r["pr_auc"]["mean"], 3), "Brier": round(r["brier"]["mean"], 3),
                    "hybrid - model": None if diff is None else round(diff["mean"], 3)}
            for scheme in r["roc_auc_ci95"]:
                row[f"difference 95% CI ({scheme})"] = \
                    None if diff is None else ci(diff["ci95"][scheme], True)
            rows.append(row)
        for name, r in tuned["splits"][split].items():
            if name == HYBRID:
                continue
            row = {"model": name, "ROC-AUC": round(r["roc_auc"]["mean"], 3),
                   "seed SD": None if r["roc_auc"]["sd"] is None else round(r["roc_auc"]["sd"], 3)}
            for scheme, pair in r["roc_auc_ci95"].items():
                row[f"95% CI ({scheme})"] = ci(pair)
            row |= {"PR-AUC": round(r["pr_auc"]["mean"], 3), "Brier": round(r["brier"]["mean"], 3),
                    "hybrid - model": round(r["hybrid_minus_model"], 3)}
            for scheme, pair in r["hybrid_minus_model_ci95"].items():
                row[f"difference 95% CI ({scheme})"] = ci(pair, True)
            rows.append(row)
        save_table(f"table2_models_{split}", rows)
    save_table("table3_tuning", [
        {"model": m, "chosen": json.dumps(t["chosen"]), "settings tried": len(t["trials"]),
         "CV ROC-AUC": round(t["cv_roc_auc"], 3), "CV SD": round(t["cv_sd"], 3)}
        for m, t in tuned["tuning"].items()])


def table_splits(split):
    rows = []
    for year, flood in split["floods"].items():
        for design, models in flood["roc_auc"].items():
            row = {"flood": year, "split": design, "training samples": split["mean_train_size"][design]}
            row |= {m: round(v["mean"], 3) for m, v in models.items()}
            d = flood["minus_event"].get(design, {}).get(HYBRID)
            row |= {"hybrid - event split": None if d is None else round(d["mean"], 3),
                    "95% CI (dates)": None if d is None else ci(d["ci95_dates"], True),
                    "95% CI (space)": None if d is None else ci(d["ci95_space"], True)}
            rows.append(row)
    save_table("table4_splits", rows)


def table_sensors(sensor):
    save_table("table5_agreement", sensor["agreement"])
    rows = [{"pair": pair, "labels": src, "n": e["n"],
             "flooded_percent": round(100 * e["flood_fraction"], 1), "model": m,
             "ROC-AUC": round(r["roc_auc"], 3), "95% CI (space)": ci(r["ci95"])}
            for pair, by in sensor["label_swap"].items() for src, e in by.items()
            for m, r in e["models"].items()]
    save_table("table6_label_swap", rows)
    rows = []
    for test, by_train in sensor["train_test"].items():
        for train, models in by_train.items():
            for m, r in models.items():
                d = r.get("hybrid_minus_model")
                rows.append({"tested on": test, "trained on": train, "model": m,
                             "ROC-AUC": round(r["roc_auc"], 3), "95% CI (space)": ci(r["ci95"]),
                             "hybrid - model": None if d is None else round(d, 3),
                             "difference 95% CI": None if d is None
                             else ci(r["hybrid_minus_model_ci95"], True)})
    save_table("table7_train_test_sensor", rows)


def table_floods(floods):
    save_table("table8_niger_floods", [
        {"test labels": sensor, "held-out flood": flood, "n": r["n"], "flooded": r["flooded"],
         "model": m, "ROC-AUC": round(v["roc_auc"], 3), "95% CI (space)": ci(v["ci95"]),
         "hybrid - model": round(v["hybrid_minus_model"], 3),
         "difference 95% CI": ci(v["hybrid_minus_model_ci95"], True)}
        for sensor, by in floods.items() for flood, r in by.items()
        for m, v in r["models"].items()])


def table_weather(weather):
    save_table("table9_weather", [
        {"test labels": sensor, "held-out flood": flood, "model": m,
         "ROC-AUC": round(v["mean"], 3), "95% CI (space)": ci(v["ci95"]),
         "minus climatology": None if m == CLIM else round(r["minus_climatology"][m]["mean"], 3),
         "difference 95% CI": None if m == CLIM else ci(r["minus_climatology"][m]["ci95"], True)}
        for sensor, by in weather.items() for flood, r in by.items()
        for m, v in r["roc_auc"].items()])
    save_table("table9_weather_effect", [
        {"test labels": sensor, "held-out flood": flood, "model": m,
         "with - without weather": round(v["mean"], 3), "95% CI (space)": ci(v["ci95"], True)}
        for sensor, by in weather.items() for flood, r in by.items()
        for m, v in r["weather_effect"].items()])


def table_discharge(result):
    save_table("table10_timing_discharge", [
        {"score": metric, "held-out flood": flood, "inputs": m, "value": round(v["mean"], 3),
         "95% CI (space)": ci(v["ci95"])}
        for metric in ("timing", "roc_auc") for flood, r in result.items()
        for m, v in r[metric].items()])


def table_checks(result):
    save_table("table11_timing_checks", [
        {"check": check, "held-out flood": flood, "maps": r["maps"].get(flood), "inputs": m,
         "timing score": round(v["mean"], 3), "95% CI (space)": ci(v["ci95"])}
        for check, r in result.items() for m, by in r["timing"].items() for flood, v in by.items()])


# --------------------------------------------------------------- figures ----
def figure_maps(samples, lat_range, lon_range):
    """Where each flood was, and where the model puts the second one."""
    hybrid = np.load(MODELS / "seed_predictions.npz")["hybrid"].mean(axis=0)
    df = samples.assign(hybrid=hybrid)
    df = df[df["source"] != "S2"]
    panels = [("(a) Observed, 2020 (training flood)", df[df["year"] == 2020], "label"),
              ("(b) Observed, 2024 (test flood)", df[df["year"] == 2024], "label"),
              ("(c) CNN-LSTM score, 2024", df[df["year"] == 2024], "hybrid")]
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 3.35), sharey=True, layout="constrained")
    for ax, (title, part, column) in zip(axes, panels):
        g = part.groupby(["lat", "lon"])[column].mean().unstack("lon")
        lat = np.arange(lat_range[0], lat_range[1] + 0.005, 0.01)
        lon = np.arange(lon_range[0], lon_range[1] + 0.005, 0.01)
        g.index, g.columns = g.index.round(3), g.columns.round(3)
        g = g.reindex(index=lat.round(3), columns=lon.round(3))
        im = ax.imshow(g.to_numpy(), origin="lower", cmap=SEQUENTIAL, vmin=0, vmax=1,
                       extent=[lon[0] - .005, lon[-1] + .005, lat[0] - .005, lat[-1] + .005],
                       aspect=1 / np.cos(np.radians(25.7)), interpolation="nearest")
        ax.set_title(title, loc="left")
        ax.set_xlabel("Longitude (°E)")
        ax.set_xticks([89.6, 89.7, 89.8])
        ax.spines[["top", "right"]].set_visible(True)
    axes[0].set_ylabel("Latitude (°N)")
    bar = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.01)
    bar.set_label("Share of observations flooded (a, b);\nmean score (c)")
    bar.outline.set_linewidth(0.5)
    save_figure("fig1_maps", fig)


def figure_models(seed, tuned):
    order = [("Persistence (*)", "Persistence†"), (CLIM, "Climatology"), (HYBRID, "CNN-LSTM (hybrid)"),
             ("CNN only", "CNN only"), ("LSTM only", "LSTM only"),
             ("Logistic regression (tuned)", "Logistic regression"),
             ("Random forest (tuned)", "Random forest"),
             ("Gradient boosting (tuned)", "Gradient boosting"), ("k-NN (tuned)", "k-NN"),
             (DIST, "Distance to river only")]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), sharey=True, sharex=True,
                             layout="constrained")
    for ax, split, title in ((axes[0], "test", "(a) 2024 flood, same tile"),
                             (axes[1], "external", "(b) Sentinel-2 labels, 15 October 2024")):
        for i, (key, _) in enumerate(order):
            r = seed["splits"][split]["models"].get(key) or tuned["splits"][split][key]
            lo, hi = r["roc_auc_ci95"]["space"]
            colour = COLOUR.get(key, "#8a8a8a")
            ax.plot([lo, hi], [i, i], color=colour, lw=1.6, solid_capstyle="round")
            ax.plot(r["roc_auc"]["mean"], i, MARKER.get(key, "D"), color=colour, ms=5.5,
                    mec="white", mew=0.7)
            ax.annotate(f"{r['roc_auc']['mean']:.2f}", (hi, i), xytext=(4, 0), fontsize=7,
                        textcoords="offset points", va="center", color=MUTED)
        ax.axvline(0.5, color=MUTED, lw=0.7, ls=(0, (3, 2)))
        ax.set_title(title, loc="left")
        ax.set_xlabel("ROC-AUC (95% interval, spatial blocks)")
        ax.set_xlim(0.38, 1.03)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(order)), [label for _, label in order])
    axes[0].invert_yaxis()
    save_figure("fig2_models", fig)


def grouped_dots(ax, labels, series, title, ylabel=None):
    """series: [(model, [(mean, lo, hi), ...])]; one dot per label and model."""
    for k, (model, values) in enumerate(series):
        x = np.arange(len(labels)) + (k - (len(series) - 1) / 2) * 0.22
        mean, lo, hi = np.array(values, float).T
        ax.vlines(x, lo, hi, color=COLOUR[model], lw=1.6)
        ax.plot(x, mean, MARKER[model], color=COLOUR[model], ms=5.5, mec="white", mew=0.7,
                label={DIST: "Distance to river only"}.get(model, model))
    ax.axhline(0.5, color=MUTED, lw=0.7, ls=(0, (3, 2)))
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0.38, 1.02)
    ax.set_title(title, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    if ylabel:
        ax.set_ylabel(ylabel)


def figure_splits(split):
    designs = ["random", "date", "space", "event", "event+space"]
    labels = ["Random", "Date", "Space", "Event", "Event +\nspace"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6), sharey=True, layout="constrained")
    for ax, year, letter in ((axes[0], "2020", "a"), (axes[1], "2024", "b")):
        auc = split["floods"][year]["roc_auc"]
        grouped_dots(ax, labels, [
            (m, [(auc[d][m]["mean"], *auc[d][m]["ci95_space"]) for d in designs])
            for m in (HYBRID, CLIM, DIST)],
            f"({letter}) Tested on the {year} flood", "ROC-AUC" if letter == "a" else None)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside upper center", ncols=3, frameon=False)
    save_figure("fig3_splits", fig)


def figure_floods(floods):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6), sharey=True, layout="constrained")
    for ax, source, title in ((axes[0], "VIIRS", "(a) VIIRS labels"),
                              (axes[1], "S2", "(b) Sentinel-2 labels")):
        by = {k: v["models"] for k, v in floods[source].items() if k != "all"}
        grouped_dots(ax, list(by), [(m, [(r[m]["roc_auc"], *r[m]["ci95"]) for r in by.values()])
                                    for m in (HYBRID, CLIM, DIST)],
                     title, "ROC-AUC" if source == "VIIRS" else None)
        ax.set_xlabel("Niger flood left out of the training")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3,
               frameon=False)
    save_figure("fig5_niger_floods", fig)


def figure_sensors(sensor, samples):
    sources = ["S1", "VIIRS", "S2"]
    count = samples[samples["year"] == 2024]["source"].value_counts()
    names = {"S1": "Sentinel-1", "VIIRS": "VIIRS", "S2": "Sentinel-2"}
    labels = [f"{names[s]}\n(n={count[s]:,})" for s in sources]
    fig, ax = plt.subplots(figsize=(3.45, 2.7), layout="constrained")
    rows = {s: sensor["train_test"][s]["S1 + VIIRS"] for s in sources}
    grouped_dots(ax, labels, [(m, [(rows[s][m]["roc_auc"], *rows[s][m]["ci95"]) for s in sources])
                              for m in (HYBRID, CLIM, DIST)], "", "ROC-AUC")
    ax.set_xlabel("Sensor that supplies the 2024 test labels")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=3,
               frameon=False, columnspacing=0.8, handletextpad=0.1, fontsize=7)
    save_figure("fig4_sensors", fig)


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    samples = pd.read_csv(BASE / "clean_graphs" / "ml_dataset" / "samples.csv")
    tile = samples[samples["source"] != "S2"]
    lat_range = (tile["lat"].min(), tile["lat"].max())
    lon_range = (tile["lon"].min(), tile["lon"].max())
    seed, tuned = load("seed_experiment"), load("tuned_baselines")
    split, sensor = load("split_experiment"), load("sensor_experiment")
    table_data(samples)
    table_models(seed, tuned)
    table_splits(split)
    table_sensors(sensor)
    floods = json.loads((BASE / "clean_graphs" / "niger" / "flood_experiment.json").read_text())
    table_floods(floods)
    table_weather(json.loads(
        (BASE / "clean_graphs" / "niger" / "weather_experiment.json").read_text()))
    table_discharge(json.loads(
        (BASE / "clean_graphs" / "niger" / "discharge_experiment.json").read_text()))
    table_checks(json.loads(
        (BASE / "clean_graphs" / "niger" / "discharge_checks.json").read_text()))
    figure_maps(samples, lat_range, lon_range)
    figure_models(seed, tuned)
    figure_splits(split)
    figure_sensors(sensor, samples)
    figure_floods(floods)


if __name__ == "__main__":
    main()
