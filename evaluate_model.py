"""
evaluate_model.py
=================
Honest evaluation of the Brahmaputra flood classifier.

The hybrid CNN-LSTM is compared with three classical baselines that consume
exactly the same information (logistic regression, k-nearest neighbours and a
random forest), with its own two branches trained alone, and with reference
baselines that need no weather input:

    Constant          training flood fraction for every cell (at threshold 0.5
                      this is the "always flood" majority rule)
    Distance only     logistic regression on distance to river
    Climatology       how often the cell flooded on the training dates
    Persistence (*)   last observed label of the cell within 14 days, and
                      climatology where there is none

(*) Persistence sees recent flood observations that no other model is given,
and consecutive VIIRS products may share imagery, so it is a reference for
nowcasting and not a like-for-like competitor.

The following metrics are reported for four evaluation sets:

    train     2020 EO4FLOOD events (Sentinel-1 + VIIRS)
    val       two held-out 2020 events (used for early stopping)
    test      2024 EO4FLOOD events (Sentinel-1 + VIIRS) - an unseen year
    external  Sentinel-2 events - different sensor, different class
              convention and a much wider footprint (spatial transfer test)

Metrics: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier score,
log-loss and the confusion matrix, at threshold 0.5.  The calibrated hybrid
uses the two thresholds chosen on the validation dates (cnn_lstm_model.py).

Outputs (clean_graphs/ml_models/ and clean_graphs/figures/):
    metrics.json               every metric of every model and split
    evaluation_report.txt      human readable summary
    figure_5.1_roc_pr.png      ROC and precision-recall curves
    figure_5.2_confusion_matrix.png
    figure_5.3_training_history.png
    figure_5.4_calibration.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import metrics as M                                   # noqa: E402
from ml_baselines import (CellClimatology, KNNClassifier,  # noqa: E402
                          LogisticRegressionND, RandomForestND, persistence_scores)
from numpy_dl import HybridCNNLSTM                    # noqa: E402

DATA_DIR = BASE_DIR / "clean_graphs" / "ml_dataset"
MODEL_DIR = BASE_DIR / "clean_graphs" / "ml_models"
FIG_DIR = BASE_DIR / "clean_graphs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def flat_features(spatial: np.ndarray, temporal: np.ndarray) -> np.ndarray:
    """Flatten the CNN/LSTM inputs into a feature matrix for the baselines."""
    n = spatial.shape[0]
    centre_s = spatial[:, :, 2, 2]        # centre pixel of the spatial patch
    last_t = temporal[:, -1, :]           # most recent antecedent day
    mean_t = temporal.mean(axis=1)        # antecedent averages
    return np.concatenate([centre_s, last_t, mean_t], axis=1)


def standardise(train_x, x):
    mean = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std[std == 0] = 1.0
    return (x - mean) / std


def fit_baselines(spatial, temporal, labels, tr, samples, rf_seed=0):
    """Fit every baseline on the training mask ``tr`` and score all samples.

    Returns (probabilities by name, cells seen in training, samples that have a
    persistence observation).
    """
    # ---- baselines -----------------------------------------------------
    feats = flat_features(spatial, temporal)
    feats_s = standardise(feats[tr], feats)

    print("\nfitting baselines ...")
    logreg = LogisticRegressionND(C=1.0, class_weight="balanced", max_iter=800)
    logreg.fit(feats_s[tr], labels[tr])
    logreg_probs = logreg.predict_proba(feats_s)[:, 1]
    print("  logistic regression done")

    knn = KNNClassifier(n_neighbors=15, weights="distance")
    knn.fit(feats_s[tr], labels[tr])
    knn_probs = knn.predict_proba(feats_s)[:, 1]
    print("  k-nearest neighbours done")

    rf = RandomForestND(n_estimators=40, max_depth=8, min_samples_leaf=10,
                        subsample=0.8, seed=rf_seed)
    rf.fit(feats[tr], labels[tr])
    rf_probs = rf.predict_proba(feats)
    print("  random forest done")

    # ---- reference baselines ---------------------------------------------
    cells = samples[["cell_j", "cell_i"]].to_numpy()
    climatology = CellClimatology().fit(cells[tr], labels[tr])
    clim_probs = climatology.predict_proba(cells)
    seen = climatology.seen(cells)

    persistence = persistence_scores(cells, samples["date"].to_numpy(), labels)
    has_history = ~np.isnan(persistence)
    persistence = np.where(has_history, persistence, clim_probs)

    distance = feats_s[:, 2:3]            # log distance to river at the cell centre
    dist_model = LogisticRegressionND(C=1.0, class_weight="balanced", max_iter=800)
    dist_probs = dist_model.fit(distance[tr], labels[tr]).predict_proba(distance)[:, 1]
    print("  reference baselines done")

    return {
        "Logistic regression": logreg_probs,
        "k-NN (k=15)": knn_probs,
        "Random forest": rf_probs,
        "Constant": np.full(len(labels), float(labels[tr].mean())),
        "Distance only": dist_probs,
        "Climatology": clim_probs,
        "Persistence (*)": persistence,
    }, seen, has_history


def main():
    print("=" * 78)
    print("Evaluation - hybrid CNN-LSTM vs classical baselines")
    print("=" * 78)

    data = np.load(DATA_DIR / "dataset.npz", allow_pickle=True)
    spatial, temporal, labels = data["spatial"], data["temporal"], data["labels"]
    splits = {
        "train": data["train_mask"],
        "val": data["val_mask"],
        "test": data["test_mask"],
        "external": data["external_mask"],
    }

    # ---- CNN-LSTM ------------------------------------------------------
    model = HybridCNNLSTM.load(MODEL_DIR / "cnn_lstm_flood.npz")
    cnn_probs = model.predict_proba(spatial, temporal)

    # calibration, thresholds and ablations come from the same training run
    saved = np.load(MODEL_DIR / "predictions.npz")
    report = json.loads((MODEL_DIR / "training_report.json").read_text())
    if not (np.array_equal(saved["labels"], labels)
            and np.allclose(saved["hybrid_raw"], cnn_probs, atol=1e-5)):
        raise SystemExit("predictions.npz does not match the current dataset and model: "
                         "run cnn_lstm_model.py again")

    samples = pd.read_csv(DATA_DIR / "samples.csv")
    if not np.array_equal(samples["label"].to_numpy(), labels):
        raise SystemExit("samples.csv does not match dataset.npz: run data_prep.py again")
    baselines, seen, has_history = fit_baselines(
        spatial, temporal, labels, splits["train"], samples)

    models = {
        "CNN-LSTM (hybrid)": cnn_probs,
        "CNN only": saved["cnn_raw"],
        "LSTM only": saved["lstm_raw"],
        **baselines,
    }
    # the same calibrated scores at the two thresholds chosen on validation
    final = report["final_hybrid"]
    calibrated = {
        "Hybrid calibrated, F1 thr": final["threshold"],
        "Hybrid calibrated, BA thr": final["threshold_balanced_accuracy"],
    }

    results = {}
    for split_name, mask in splits.items():
        results[split_name] = {}
        for model_name, probs in models.items():
            results[split_name][model_name] = M.summary(labels[mask], probs[mask])
        for model_name, thr in calibrated.items():
            results[split_name][model_name] = {
                **M.summary(labels[mask], saved["hybrid_calibrated"][mask], threshold=thr),
                "threshold": thr}
        results[split_name]["Climatology"]["n_cells_seen_in_training"] = int(seen[mask].sum())
        results[split_name]["Persistence (*)"]["n_with_history"] = int(has_history[mask].sum())

    # ---- report --------------------------------------------------------
    header = (f"{'split':<10}{'model':<28}{'n':>7}{'acc':>8}{'prec':>8}{'rec':>8}"
              f"{'F1':>8}{'ROC-AUC':>10}{'PR-AUC':>9}{'Brier':>8}")
    lines = [header, "-" * len(header)]
    for split_name in splits:
        for model_name in results[split_name]:
            m = results[split_name][model_name]
            auc = "n/a" if m["roc_auc"] is None else f"{m['roc_auc']:.3f}"
            pr = "n/a" if m["pr_auc"] is None else f"{m['pr_auc']:.3f}"
            lines.append(f"{split_name:<10}{model_name:<28}{m['n']:>7}"
                         f"{m['accuracy'] * 100:>7.1f}%{m['precision'] * 100:>7.1f}%"
                         f"{m['recall'] * 100:>7.1f}%{m['f1'] * 100:>7.1f}%"
                         f"{auc:>10}{pr:>9}{m['brier']:>8.3f}")
    lines.append("(*) uses flood observations of earlier dates; other models do not. "
                 "Samples with such an observation: "
                 + ", ".join(f"{s} {int(has_history[m].sum())}/{int(m.sum())}"
                             for s, m in splits.items()))
    lines.append("Climatology, samples in cells seen in training: "
                 + ", ".join(f"{s} {int(seen[m].sum())}/{int(m.sum())}"
                             for s, m in splits.items()))
    table = "\n".join(lines)
    print("\n" + table)

    (MODEL_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    (BASE_DIR / "clean_graphs" / "evaluation_report.txt").write_text(
        "Brahmaputra flood classifier - evaluation\n" + "=" * 78 + "\n" + table + "\n")
    print(f"\nmetrics -> {MODEL_DIR / 'metrics.json'}")

    # ---- figures -------------------------------------------------------
    shown = {k: models[k] for k in ("CNN-LSTM (hybrid)", "Logistic regression",
                                    "k-NN (k=15)", "Random forest", "Climatology")}
    plot_roc_pr(shown, labels, splits)
    plot_confusion(shown, labels, splits)
    plot_training_history()
    plot_calibration({**shown, "Hybrid calibrated": saved["hybrid_calibrated"]},
                     labels, splits)
    print(f"figures -> {FIG_DIR}")


# ---------------------------------------------------------------------------
def plot_roc_pr(models, labels, splits):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for row, split_name in enumerate(["test", "external"]):
        mask = splits[split_name]
        y = labels[mask]
        ax = axes[row, 0]
        for model_name, probs in models.items():
            if len(np.unique(y)) < 2:
                continue
            fpr, tpr, _ = M.roc_curve(y, probs[mask])
            auc = M.roc_auc_score(y, probs[mask])
            ax.plot(fpr, tpr, lw=2, label=f"{model_name} (AUC {auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title(f"ROC - {split_name} split (n={int(mask.sum()):,})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")

        ax = axes[row, 1]
        base = float(y.mean())
        for model_name, probs in models.items():
            precision, recall, _ = M.precision_recall_curve(y, probs[mask])
            ax.plot(recall, precision, lw=2, label=model_name)
        ax.axhline(base, color="k", ls="--", lw=1, alpha=0.6,
                   label=f"no-skill ({base:.2f})")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"Precision-Recall - {split_name} split")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    path = FIG_DIR / "figure_5.1_roc_pr.png"
    plt.savefig(path, dpi=160, facecolor="white")
    plt.close()
    print(f"  saved {path.name}")


def plot_confusion(models, labels, splits):
    mask = splits["test"]
    y = labels[mask]
    fig, axes = plt.subplots(1, len(models), figsize=(4.1 * len(models), 4.2))
    for ax, (model_name, probs) in zip(np.atleast_1d(axes), models.items()):
        pred = (probs[mask] >= 0.5).astype(int)
        cm = M.confusion_matrix(y, pred)
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=15,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["dry", "flood"])
        ax.set_yticks([0, 1], ["dry", "flood"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("observed")
        ax.set_title(model_name, fontsize=11)
    fig.suptitle("Confusion matrices - 2024 test events (Sentinel-1 + VIIRS)", y=1.02)
    plt.tight_layout()
    path = FIG_DIR / "figure_5.2_confusion_matrix.png"
    plt.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  saved {path.name}")


def plot_training_history():
    hist_path = MODEL_DIR / "training_history.json"
    if not hist_path.exists():
        return
    hist = json.loads(hist_path.read_text())
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["train_loss"], label="training loss")
    ax[0].plot(hist["val_loss"], label="validation loss")
    ax[0].set_xlabel("epoch")
    ax[0].set_ylabel("binary cross-entropy")
    ax[0].set_title("Training history")
    ax[0].grid(alpha=0.3)
    ax[0].legend()
    ax[1].plot(hist["val_accuracy"], color="tab:green")
    ax[1].set_xlabel("epoch")
    ax[1].set_ylabel("validation accuracy")
    ax[1].set_ylim(0, 1)
    ax[1].grid(alpha=0.3)
    ax[1].set_title("Validation accuracy")
    plt.tight_layout()
    path = FIG_DIR / "figure_5.3_training_history.png"
    plt.savefig(path, dpi=160, facecolor="white")
    plt.close()
    print(f"  saved {path.name}")


def plot_calibration(models, labels, splits):
    mask = splits["test"]
    y = labels[mask]
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="perfect calibration")
    for model_name, probs in models.items():
        centres, observed, counts = M.calibration_table(y, probs[mask], n_bins=8)
        if len(centres) == 0:
            continue
        ax.plot(centres, observed, "o-", lw=2, ms=6, label=model_name)
    ax.set_xlabel("predicted flood probability")
    ax.set_ylabel("observed flood frequency")
    ax.set_title(f"Reliability diagram - 2024 test events (n={int(mask.sum()):,})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout()
    path = FIG_DIR / "figure_5.4_calibration.png"
    plt.savefig(path, dpi=160, facecolor="white")
    plt.close()
    print(f"  saved {path.name}")


if __name__ == "__main__":
    main()
