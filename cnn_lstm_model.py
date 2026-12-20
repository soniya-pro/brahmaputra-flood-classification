"""
cnn_lstm_model.py
=================
Training of the hybrid CNN-LSTM flood classifier.

Architecture (identical to the one described in the paper)::

    CNN branch   3 x 5 x 5 spatial patch -> Conv2D(16) -> MaxPool -> Conv2D(32)
                  -> global average pooling                    (spatial context)
    LSTM branch  7-day antecedent series -> LSTM(32)           (temporal context)
    fusion       concat(CNN, LSTM) -> Dense(32, ReLU) -> Dropout -> Dense(1)

Training protocol
-----------------
1. *Grouped cross-validation*: the EO4FLOOD events are grouped by acquisition
   date, so a validation fold never contains cells of the event it
   validates.  Five folds give an honest performance estimate for the
   training period and the number of epochs to use.
2. The final model is trained on the 2020 events (minus two held-out events),
   using the epoch count obtained by cross-validation.
3. *Platt scaling* is fitted on the two held-out dates and applied to the
   test and external predictions (probability calibration).
4. The decision threshold is selected on the same held-out dates, on the
   calibrated probabilities it is applied to.  Two are stored: the one that
   maximises F1, and the one that maximises balanced accuracy.  The held-out
   dates are about 85 % flooded, and at that prevalence F1 is close to its
   maximum when every cell is called flooded, so the F1 threshold alone can be
   uninformative.

Outputs: cnn_lstm_flood.npz (hybrid weights), training_report.json (CV,
ablations, calibration) and predictions.npz (raw and calibrated probability of
every sample for the three models, in the row order of samples.csv).

The same protocol is repeated for two ablations (CNN branch only and LSTM
branch only) so that the contribution of each branch can be quantified.

The implementation uses the dependency-free NumPy engine in ``numpy_dl.py``
(PyTorch cannot be imported on this machine because Windows Smart App Control
blocks the unsigned ``torch.dll``; the engine is verified against central
finite differences in ``tests/test_numpy_dl.py``).

Run::

    python cnn_lstm_model.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import metrics as M                                     # noqa: E402
from numpy_dl import HybridCNNLSTM, bce_with_logits, sigmoid, train_model  # noqa: E402

DATA_DIR = BASE_DIR / "clean_graphs" / "ml_dataset"
MODEL_DIR = BASE_DIR / "clean_graphs" / "ml_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "cnn_lstm_flood.npz"
HISTORY_PATH = MODEL_DIR / "training_history.json"
TRAIN_REPORT = MODEL_DIR / "training_report.json"
PREDICTIONS_PATH = MODEL_DIR / "predictions.npz"

SEED = 42
EPOCHS = 60
BATCH = 64
LR = 1e-3
PATIENCE = 10
N_FOLDS = 5


# ---------------------------------------------------------------------------
def load_dataset():
    data = np.load(DATA_DIR / "dataset.npz", allow_pickle=True)
    samples = pd.read_csv(DATA_DIR / "samples.csv")
    return {
        "spatial": data["spatial"],
        "temporal": data["temporal"],
        "labels": data["labels"],
        "train": data["train_mask"],
        "val": data["val_mask"],
        "test": data["test_mask"],
        "external": data["external_mask"],
        "dates": samples["date"].to_numpy(),
        "sources": samples["source"].to_numpy(),
    }


def build_model(kind: str, spatial_shape, n_time_features, seed=SEED):
    """kind in {'hybrid', 'cnn', 'lstm'}."""
    if kind == "hybrid":
        return HybridCNNLSTM(spatial_shape=spatial_shape, n_time_features=n_time_features,
                             conv_channels=(16, 32), lstm_hidden=32, dense_units=32,
                             dropout=0.30, seed=seed)
    if kind == "cnn":
        return HybridCNNLSTM(spatial_shape=spatial_shape, n_time_features=None,
                             conv_channels=(16, 32), lstm_hidden=32, dense_units=32,
                             dropout=0.30, seed=seed)
    if kind == "lstm":
        return HybridCNNLSTM(spatial_shape=None, n_time_features=n_time_features,
                             conv_channels=(16, 32), lstm_hidden=32, dense_units=32,
                             dropout=0.30, seed=seed)
    raise ValueError(kind)


def class_weight(y: np.ndarray) -> float:
    n_pos = float(y.sum())
    n_neg = float(len(y) - n_pos)
    return n_neg / max(n_pos, 1.0)


def cross_validate(kind, spatial, temporal, labels, dates, train_mask, verbose=True):
    """Grouped (by event date) 5-fold cross-validation on the training period."""
    train_dates = sorted(set(dates[train_mask]))
    rng = np.random.default_rng(SEED)
    shuffled = list(rng.permutation(train_dates))
    folds = np.array_split(np.array(shuffled), N_FOLDS)

    aucs, best_epochs, fold_rows = [], [], []
    for k, fold_dates in enumerate(folds):
        held = np.isin(dates, fold_dates) & train_mask
        kept = train_mask & ~held
        model = build_model(kind, spatial.shape[1:], temporal.shape[2])
        hist = train_model(model,
                           spatial[kept], temporal[kept], labels[kept],
                           x_val_spatial=spatial[held], x_val_temporal=temporal[held],
                           y_val=labels[held],
                           epochs=EPOCHS, batch_size=BATCH, lr=LR,
                           pos_weight=class_weight(labels[kept]),
                           patience=PATIENCE, verbose=False, seed=k)
        probs = model.predict_proba(spatial[held], temporal[held])
        m = M.summary(labels[held], probs)
        aucs.append(m["roc_auc"])
        best_epochs.append(hist["best_epoch"])
        fold_rows.append({
            "fold": k, "held_dates": [str(d) for d in fold_dates],
            "n": int(held.sum()), "roc_auc": m["roc_auc"], "accuracy": m["accuracy"],
            "f1": m["f1"], "best_epoch": int(hist["best_epoch"]),
        })
        if verbose:
            print(f"    fold {k + 1}/{N_FOLDS}: n={int(held.sum()):>5d} "
                  f"AUC={m['roc_auc']:.3f} acc={m['accuracy'] * 100:.1f}% "
                  f"(best epoch {hist['best_epoch']})")
    return {
        "folds": fold_rows,
        "mean_roc_auc": float(np.nanmean(aucs)),
        "std_roc_auc": float(np.nanstd(aucs)),
        "median_best_epoch": int(np.median(best_epochs)),
    }


def platt_scale(logits: np.ndarray, y: np.ndarray, max_iter=100, tol=1e-10):
    """Fit p = sigmoid(a * z + b) on the held-out dates (Platt, 1999).

    Newton's method with step halving on the mean log-loss, using Platt's
    smoothed targets so that the fit stays finite for separable data.
    """
    z = np.asarray(logits, dtype="float64").reshape(-1)
    y = np.asarray(y).reshape(-1).astype(int)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Platt scaling needs both classes in the calibration set")
    target = np.where(y == 1, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))
    X = np.column_stack([z, np.ones_like(z)])

    def loss(theta):
        s = X @ theta
        return float(np.mean(np.logaddexp(0.0, s) - target * s))

    theta = np.array([0.0, np.log((n_pos + 1.0) / (n_neg + 1.0))])
    current = loss(theta)
    for _ in range(max_iter):
        p = sigmoid(X @ theta)
        grad = X.T @ (p - target) / len(z)
        if np.abs(grad).max() < tol:
            break
        hess = (X * (p * (1.0 - p))[:, None]).T @ X / len(z) + 1e-12 * np.eye(2)
        step = np.linalg.solve(hess, grad)
        scale = 1.0
        while scale > 1e-10 and loss(theta - scale * step) > current:
            scale *= 0.5
        if scale <= 1e-10:
            break
        theta = theta - scale * step
        current = loss(theta)
    return float(theta[0]), float(theta[1])


def select_threshold(y: np.ndarray, probs: np.ndarray, criterion: str) -> float:
    """Threshold maximising 'f1' or 'balanced_accuracy' on the given scores.

    Every distinct score is tried, so the result does not depend on a grid.
    ``probs`` must be on the scale the threshold is later applied to.
    """
    y = np.asarray(y).astype(int)
    probs = np.asarray(probs, dtype="float64")
    best_t, best_score = 0.5, -1.0
    for t in np.unique(probs):
        pred = (probs >= t).astype(int)
        if criterion == "f1":
            score = M.f1_score(y, pred)
        elif criterion == "balanced_accuracy":
            score = 0.5 * (M.recall_score(y, pred) + M.recall_score(1 - y, 1 - pred))
        else:
            raise ValueError(criterion)
        if score > best_score:
            best_score, best_t = score, float(t)
    return best_t


# ---------------------------------------------------------------------------
def main():
    print("=" * 78)
    print("Hybrid CNN-LSTM training - Brahmaputra flood classification")
    print("=" * 78)

    ds = load_dataset()
    x_sp, x_tp, y, dates = ds["spatial"], ds["temporal"], ds["labels"], ds["dates"]
    tr, va, te, ex = ds["train"], ds["val"], ds["test"], ds["external"]

    print(f"train {tr.sum():>6,} samples ({y[tr].mean() * 100:.1f}% flooded) | "
          f"val {va.sum():>5,} ({y[va].mean() * 100:.1f}%) | "
          f"test {te.sum():>6,} ({y[te].mean() * 100:.1f}%) | "
          f"external {ex.sum():>6,} ({y[ex].mean() * 100:.1f}%)")

    report = {}
    predictions = {}

    # ---- cross-validated epoch selection + ablations -------------------
    for kind in ["hybrid", "cnn", "lstm"]:
        print(f"\n[cross-validation] {kind}")
        cv = cross_validate(kind, x_sp, x_tp, y, dates, tr)
        report[f"cv_{kind}"] = cv
        print(f"    mean ROC-AUC {cv['mean_roc_auc']:.3f} +/- {cv['std_roc_auc']:.3f} | "
              f"median best epoch {cv['median_best_epoch']}")

    # ---- final models ---------------------------------------------------
    for kind in ["hybrid", "cnn", "lstm"]:
        n_epochs = max(5, report[f"cv_{kind}"]["median_best_epoch"] + 5)
        print(f"\n[final training] {kind} for {n_epochs} epochs")
        model = build_model(kind, x_sp.shape[1:], x_tp.shape[2])
        hist = train_model(model,
                           x_sp[tr], x_tp[tr], y[tr],
                           x_val_spatial=x_sp[va], x_val_temporal=x_tp[va], y_val=y[va],
                           epochs=n_epochs, batch_size=BATCH, lr=LR,
                           pos_weight=class_weight(y[tr]),
                           patience=PATIENCE, verbose=True, seed=0)
        logits, _ = model.forward(x_sp[va], x_tp[va])
        val_probs = sigmoid(logits.reshape(-1))
        a, b = platt_scale(logits.reshape(-1), y[va])
        all_logits, _ = model.forward(x_sp, x_tp)
        all_logits = all_logits.reshape(-1).astype("float64")
        probs = sigmoid(a * all_logits + b)
        threshold = select_threshold(y[va], probs[va], "f1")
        threshold_bal = select_threshold(y[va], probs[va], "balanced_accuracy")
        predictions[f"{kind}_raw"] = sigmoid(all_logits)
        predictions[f"{kind}_calibrated"] = probs
        entry = {
            "n_epochs": n_epochs,
            "platt": {"a": a, "b": b},
            "threshold": threshold,
            "threshold_balanced_accuracy": threshold_bal,
            "n_parameters": int(sum(v.size for v in model.params().values())),
            "splits": {},
            "splits_balanced_accuracy_threshold": {},
        }
        for name, mask in (("train", tr), ("val", va), ("test", te), ("external", ex)):
            entry["splits"][name] = M.summary(y[mask], probs[mask], threshold=threshold)
            entry["splits_balanced_accuracy_threshold"][name] = M.summary(
                y[mask], probs[mask], threshold=threshold_bal)
        report[f"final_{kind}"] = entry
        if kind == "hybrid":
            model.save(MODEL_PATH)
            HISTORY_PATH.write_text(json.dumps({
                "train_loss": [float(v) for v in hist["train_loss"]],
                "val_loss": [float(v) for v in hist["val_loss"]],
                "val_accuracy": [float(v) for v in hist["val_acc"]],
                "learning_rate": [float(v) for v in hist["lr"]],
                "best_epoch": int(hist["best_epoch"]),
                "best_val_loss": float(hist["best_val_loss"]),
                "epochs_run": len(hist["train_loss"]),
            }, indent=2))
            np.save(MODEL_DIR / "validation_probs.npy", val_probs)
            np.save(MODEL_DIR / "validation_labels.npy", y[va])
        print(f"    -> val accuracy {entry['splits']['val']['accuracy'] * 100:.1f}% | "
              f"test AUC {entry['splits']['test']['roc_auc']:.3f} | "
              f"external AUC {entry['splits']['external']['roc_auc']:.3f}")

    np.savez_compressed(PREDICTIONS_PATH, labels=y, **predictions)
    TRAIN_REPORT.write_text(json.dumps(report, indent=2))
    print(f"\nmodel saved -> {MODEL_PATH}")
    print(f"report      -> {TRAIN_REPORT}")
    print(f"predictions -> {PREDICTIONS_PATH}")
    print("=" * 78)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"total runtime {(time.time() - t0) / 60:.1f} min")
