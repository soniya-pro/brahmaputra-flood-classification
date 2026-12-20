"""
tests/test_numpy_dl.py
======================
Correctness tests for the pure-NumPy deep-learning library.

Run with::

    python tests/test_numpy_dl.py

The tests verify that

* every layer's analytical gradients agree with central finite differences,
* the convolution produces the expected output for trivial inputs,
* the optimiser actually reduces the loss on a small separable problem.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from numpy_dl import (  # noqa: E402
    Conv2D, Dense, HybridCNNLSTM, LSTM, MaxPool2D, Adam, bce_with_logits,
    numerical_gradient, sigmoid,
)

FAILURES = []


def check(name: str, ok: bool, detail: str = ""):
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name}{(' - ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def max_rel_error(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.maximum(np.abs(a).max(), 1e-12)
    return float(np.abs(a - b).max() / denom)


def test_conv2d_gradient():
    print("\nConv2D")
    rng = np.random.default_rng(0)
    conv = Conv2D(2, 3, kernel=3, padding="same", rng=rng, name="c")
    x = rng.normal(size=(4, 2, 7, 7))
    dout = rng.normal(size=(4, 3, 7, 7))
    out, cache = conv.forward(x)
    dx, grads = conv.backward(dout, cache)

    eps = 1e-6
    num_dx = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        xp = x.copy(); xp[idx] += eps
        xm = x.copy(); xm[idx] -= eps
        num_dx[idx] = (np.sum(conv.forward(xp)[0] * dout) - np.sum(conv.forward(xm)[0] * dout)) / (2 * eps)
    check("dX matches numerical", max_rel_error(dx, num_dx) < 1e-4,
          f"rel err {max_rel_error(dx, num_dx):.2e}")

    num_dW = np.zeros_like(conv.W)
    original = conv.W.copy()
    for idx in np.ndindex(conv.W.shape):
        wp = original.copy(); wp[idx] += eps
        wm = original.copy(); wm[idx] -= eps
        conv.W = wp; op = conv.forward(x)[0]
        conv.W = wm; om = conv.forward(x)[0]
        num_dW[idx] = (np.sum(op * dout) - np.sum(om * dout)) / (2 * eps)
    conv.W = original
    check("dW matches numerical", max_rel_error(grads["c.W"], num_dW) < 1e-4,
          f"rel err {max_rel_error(grads['c.W'], num_dW):.2e}")

    # constant input -> constant output equal to the bias
    conv2 = Conv2D(1, 2, kernel=3, padding="same", rng=np.random.default_rng(1))
    conv2.W = np.zeros_like(conv2.W)
    conv2.b = np.array([0.5, -0.25])
    out = conv2.forward(np.ones((1, 1, 5, 5)))[0]
    check("constant input gives bias output", np.allclose(out[:, 0], 0.5) and np.allclose(out[:, 1], -0.25))


def test_pool_gradient():
    print("\nMaxPool2D")
    rng = np.random.default_rng(3)
    pool = MaxPool2D(2)
    x = rng.normal(size=(3, 2, 6, 6))
    dout = rng.normal(size=(3, 2, 3, 3))
    out, cache = pool.forward(x)
    dx, _ = pool.backward(dout, cache)
    eps = 1e-6
    num_dx = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        xp = x.copy(); xp[idx] += eps
        xm = x.copy(); xm[idx] -= eps
        num_dx[idx] = (np.sum(pool.forward(xp)[0] * dout) - np.sum(pool.forward(xm)[0] * dout)) / (2 * eps)
    check("dX matches numerical", max_rel_error(dx, num_dx) < 1e-4,
          f"rel err {max_rel_error(dx, num_dx):.2e}")
    check("max value property", np.allclose(out, x.reshape(3, 2, 3, 2, 3, 2).max(axis=(3, 5))))


def test_lstm_gradient():
    print("\nLSTM")
    rng = np.random.default_rng(5)
    lstm = LSTM(3, 4, rng=rng)
    x = rng.normal(size=(2, 5, 3))
    dout = rng.normal(size=(2, 4))
    out, cache = lstm.forward(x)
    dx, grads = lstm.backward(dout, cache)

    eps = 1e-6
    num_dx = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        xp = x.copy(); xp[idx] += eps
        xm = x.copy(); xm[idx] -= eps
        num_dx[idx] = (np.sum(lstm.forward(xp)[0] * dout) - np.sum(lstm.forward(xm)[0] * dout)) / (2 * eps)
    check("dX matches numerical", max_rel_error(dx, num_dx) < 1e-4,
          f"rel err {max_rel_error(dx, num_dx):.2e}")

    num_dWx = np.zeros_like(lstm.Wx)
    original = lstm.Wx.copy()
    for idx in np.ndindex(lstm.Wx.shape):
        wp = original.copy(); wp[idx] += eps
        wm = original.copy(); wm[idx] -= eps
        lstm.Wx = wp; op = lstm.forward(x)[0]
        lstm.Wx = wm; om = lstm.forward(x)[0]
        num_dWx[idx] = (np.sum(op * dout) - np.sum(om * dout)) / (2 * eps)
    lstm.Wx = original
    check("dWx matches numerical", max_rel_error(grads["lstm.Wx"], num_dWx) < 1e-4,
          f"rel err {max_rel_error(grads['lstm.Wx'], num_dWx):.2e}")


def test_dense_gradient():
    print("\nDense")
    rng = np.random.default_rng(7)
    dense = Dense(4, 3, activation="relu", rng=rng)
    x = rng.normal(size=(5, 4))
    dout = rng.normal(size=(5, 3))
    out, cache = dense.forward(x)
    dx, grads = dense.backward(dout, cache)
    eps = 1e-6
    num_dx = np.zeros_like(x)
    for idx in np.ndindex(x.shape):
        xp = x.copy(); xp[idx] += eps
        xm = x.copy(); xm[idx] -= eps
        num_dx[idx] = (np.sum(dense.forward(xp)[0] * dout) - np.sum(dense.forward(xm)[0] * dout)) / (2 * eps)
    check("dX matches numerical", max_rel_error(dx, num_dx) < 1e-4,
          f"rel err {max_rel_error(dx, num_dx):.2e}")


def test_full_model_gradient():
    print("\nHybridCNN-LSTM")
    rng = np.random.default_rng(11)
    model = HybridCNNLSTM(spatial_shape=(2, 5, 5), n_time_features=4,
                           conv_channels=(4, 6), lstm_hidden=5, dense_units=6,
                           dropout=0.0, seed=1)
    spatial = rng.normal(size=(6, 2, 5, 5))
    temporal = rng.normal(size=(6, 7, 4))
    y = (rng.random(6) > 0.5).astype("float64")

    logits, cache = model.forward(spatial, temporal, training=False)
    loss, dlogits = bce_with_logits(logits, y)
    grads = model.backward(dlogits, cache)

    numeric = numerical_gradient(model, spatial, temporal, y, eps=1e-5)
    worst = 0.0
    worst_name = ""
    for name, g in grads.items():
        if name not in numeric:
            continue
        err = max_rel_error(g, numeric[name])
        if err > worst:
            worst, worst_name = err, name
    check("all parameter gradients match numerical", worst < 1e-3,
          f"worst rel err {worst:.2e} at {worst_name}")


def test_training_reduces_loss():
    print("\nTraining sanity")
    rng = np.random.default_rng(13)
    model = HybridCNNLSTM(spatial_shape=(1, 3, 3), n_time_features=2,
                           conv_channels=(4, 8), lstm_hidden=4, dense_units=8,
                           dropout=0.0, seed=2)
    n = 120
    y = (rng.random(n) > 0.5).astype("float64")
    spatial = rng.normal(size=(n, 1, 3, 3)) + y[:, None, None, None] * 1.5
    temporal = rng.normal(size=(n, 5, 2)) + y[:, None, None] * 1.5
    params = model.params()
    opt = Adam(params, lr=0.02)
    first = last = None
    for epoch in range(60):
        logits, cache = model.forward(spatial, temporal)
        loss, dlogits = bce_with_logits(logits, y)
        if first is None:
            first = loss
        grads = model.backward(dlogits, cache)
        opt.step(grads)
        last = loss
    check("loss decreases", last < first * 0.5, f"{first:.4f} -> {last:.4f}")


def main():
    print("=" * 68)
    print("numpy_dl test suite")
    print("=" * 68)
    test_conv2d_gradient()
    test_pool_gradient()
    test_lstm_gradient()
    test_dense_gradient()
    test_full_model_gradient()
    test_training_reduces_loss()
    print("\n" + "=" * 68)
    if FAILURES:
        print(f"{len(FAILURES)} TEST(S) FAILED: {FAILURES}")
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
