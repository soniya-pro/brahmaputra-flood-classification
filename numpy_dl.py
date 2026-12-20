"""
numpy_dl.py
===========
A small, self-contained deep-learning library written in pure NumPy.

Why
---
PyTorch cannot be imported on this machine: Windows Smart App Control blocks
the unsigned ``torch.dll``::

    OSError: [WinError 4551] An Application Control policy has blocked this
    file. Error loading "...\\site-packages\\torch\\lib\\torch.dll"

Rather than making the project unusable, the hybrid CNN-LSTM model is
implemented here with NumPy only.  The implementation follows the standard
definitions of convolution, max-pooling, LSTM and the binary cross-entropy
loss; ``tests/test_numpy_dl.py`` verifies every gradient against central
finite differences and checks the model against a NumPy reference
implementation of a feed-forward network.

If PyTorch *is* importable (e.g. on the user's university machine) the same
architecture can still be used - see ``cnn_lstm_model.py``.

Implemented layers
------------------
    Conv2D      2-D convolution with 'same'/'valid' padding and stride
    MaxPool2D   2-D max pooling
    GlobalAvgPool2D
    Flatten
    LSTM        single layer, full BPTT
    Dense       fully connected layer (linear / relu / sigmoid / tanh)
    Dropout     inverted dropout (training only)

Optimisers
----------
    Adam with learning-rate scheduling and early stopping helpers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


# ===========================================================================
# Activations
# ===========================================================================
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def dsigmoid(y):
    return y * (1.0 - y)


def tanh(x):
    return np.tanh(x)


def dtanh(y):
    return 1.0 - y ** 2


def relu(x):
    return np.maximum(x, 0.0)


def drelu(y):
    return (y > 0).astype(y.dtype)


def linear(x):
    return x


def dlinear(y):
    return np.ones_like(y)


ACTIVATIONS = {
    "linear": (linear, dlinear),
    "relu": (relu, drelu),
    "sigmoid": (sigmoid, dsigmoid),
    "tanh": (tanh, dtanh),
}


# ===========================================================================
# Layers
# ===========================================================================
class Layer:
    """Base class: ``forward`` returns (output, cache); ``backward`` returns
    (d_input, grads)."""

    def forward(self, x, training: bool = False):
        raise NotImplementedError

    def backward(self, dout, cache):
        raise NotImplementedError

    def params(self) -> dict:
        return {}

    def set_params(self, params: dict):
        return None


class Conv2D(Layer):
    """2-D convolution implemented with im2col.

    Parameters
    ----------
    in_channels, out_channels : int
    kernel : int or (int, int)
    stride : int
    padding : int or 'same'
    """

    def __init__(self, in_channels, out_channels, kernel=3, stride=1, padding="same",
                 rng=None, name="conv"):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel = (kernel, kernel) if isinstance(kernel, int) else tuple(kernel)
        self.stride = stride
        self.padding = padding
        self.name = name
        rng = rng or np.random.default_rng()
        fan_in = in_channels * self.kernel[0] * self.kernel[1]
        scale = np.sqrt(2.0 / fan_in)
        self.W = rng.normal(0.0, scale, size=(out_channels, in_channels, *self.kernel))
        self.b = np.zeros(out_channels)

    # -- helpers ---------------------------------------------------------
    def _pad(self, x):
        if isinstance(self.padding, str) and self.padding.lower() == "same":
            ph = (self.kernel[0] - 1) // 2
            pw = (self.kernel[1] - 1) // 2
        elif isinstance(self.padding, str) and self.padding.lower() == "valid":
            ph = pw = 0
        else:
            ph = pw = int(self.padding)
        if ph == 0 and pw == 0:
            return x, 0, 0
        return np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant"), ph, pw

    def _im2col(self, x):
        """(N, C, H, W) -> (N, C*kh*kw, L) and the output shape."""
        n, c, h, w = x.shape
        kh, kw = self.kernel
        s = self.stride
        out_h = (h - kh) // s + 1
        out_w = (w - kw) // s + 1
        cols = np.empty((n, c, kh, kw, out_h, out_w), dtype=x.dtype)
        for i in range(kh):
            for j in range(kw):
                cols[:, :, i, j, :, :] = x[:, :, i:i + out_h * s:s, j:j + out_w * s:s]
        cols = cols.transpose(0, 4, 5, 1, 2, 3).reshape(n, out_h * out_w, c * kh * kw)
        return cols.transpose(0, 2, 1), out_h, out_w

    def _col2im(self, cols, padded_shape, out_h, out_w):
        n, c, h, w = padded_shape
        kh, kw = self.kernel
        s = self.stride
        cols = cols.transpose(0, 2, 1).reshape(n, out_h, out_w, c, kh, kw)
        x = np.zeros((n, c, h, w), dtype=cols.dtype)
        for i in range(kh):
            for j in range(kw):
                np.add.at(
                    x,
                    (slice(None), slice(None),
                     slice(i, i + out_h * s, s),
                     slice(j, j + out_w * s, s)),
                    cols[:, :, :, :, i, j].transpose(0, 3, 1, 2),
                )
        return x

    # -- api -------------------------------------------------------------
    def forward(self, x, training: bool = False):
        xp, ph, pw = self._pad(x)
        cols, out_h, out_w = self._im2col(xp)
        w_col = self.W.reshape(self.out_channels, -1)
        out = np.einsum("ok,nkl->nol", w_col, cols) + self.b[None, :, None]
        out = out.reshape(x.shape[0], self.out_channels, out_h, out_w)
        cache = (cols, x.shape, out_h, out_w, ph, pw)
        return out, cache

    def backward(self, dout, cache):
        cols, x_shape, out_h, out_w, ph, pw = cache
        n = x_shape[0]
        dout_flat = dout.transpose(0, 2, 3, 1).reshape(n * out_h * out_w, self.out_channels)
        cols_T = cols.transpose(0, 2, 1).reshape(n * out_h * out_w, -1)
        dW = (dout_flat.T @ cols_T).reshape(self.out_channels, self.in_channels, *self.kernel)
        db = dout_flat.sum(axis=0)

        w_col = self.W.reshape(self.out_channels, -1)
        dcols = (w_col.T @ dout_flat.T).reshape(self.in_channels * self.kernel[0] * self.kernel[1],
                                                n, out_h * out_w).transpose(1, 0, 2)
        dx = self._col2im(dcols, (x_shape[0], x_shape[1], x_shape[2] + 2 * ph,
                                  x_shape[3] + 2 * pw), out_h, out_w)
        if ph or pw:
            dx = dx[:, :, ph:ph + x_shape[2], pw:pw + x_shape[3]]
        return dx, {f"{self.name}.W": dW, f"{self.name}.b": db}

    def params(self):
        return {f"{self.name}.W": self.W, f"{self.name}.b": self.b}

    def set_params(self, params):
        self.W = params[f"{self.name}.W"]
        self.b = params[f"{self.name}.b"]


class MaxPool2D(Layer):
    def __init__(self, size=2, stride=None, name="pool"):
        self.size = size
        self.stride = stride or size
        self.name = name

    def forward(self, x, training: bool = False):
        n, c, h, w = x.shape
        s = self.size
        st = self.stride
        out_h = (h - s) // st + 1
        out_w = (w - s) // st + 1
        out = np.empty((n, c, out_h, out_w), dtype=x.dtype)
        argmax = np.zeros((n, c, out_h, out_w), dtype=np.int64)
        for i in range(out_h):
            for j in range(out_w):
                patch = x[:, :, i * st:i * st + s, j * st:j * st + s].reshape(n, c, -1)
                am = patch.argmax(axis=2)
                out[:, :, i, j] = np.take_along_axis(patch, am[:, :, None], axis=2)[:, :, 0]
                argmax[:, :, i, j] = am
        cache = (x.shape, argmax, s, st)
        return out, cache

    def backward(self, dout, cache):
        x_shape, argmax, s, st = cache
        n, c, h, w = x_shape
        dx = np.zeros(x_shape, dtype=dout.dtype)
        out_h, out_w = dout.shape[2], dout.shape[3]
        for i in range(out_h):
            for j in range(out_w):
                onehot = np.zeros((n, c, s * s), dtype=dout.dtype)
                np.put_along_axis(onehot, argmax[:, :, i, j][:, :, None],
                                  np.ones((n, c, 1)), axis=2)
                contribution = onehot * dout[:, :, i, j][:, :, None]
                dx[:, :, i * st:i * st + s, j * st:j * st + s] += contribution.reshape(
                    n, c, s, s)
        return dx, {}

    def params(self):
        return {}


class GlobalAvgPool2D(Layer):
    def forward(self, x, training: bool = False):
        return x.mean(axis=(2, 3)), x.shape

    def backward(self, dout, cache):
        shape = cache
        h, w = shape[2], shape[3]
        return np.broadcast_to(dout[:, :, None, None] / float(h * w), shape).copy(), {}

    def params(self):
        return {}


class Flatten(Layer):
    def forward(self, x, training: bool = False):
        return x.reshape(x.shape[0], -1), x.shape

    def backward(self, dout, cache):
        return dout.reshape(cache), {}

    def params(self):
        return {}


class Dense(Layer):
    def __init__(self, in_features, out_features, activation="relu", rng=None, name="dense"):
        self.in_features = in_features
        self.out_features = out_features
        self.activation = activation
        self.name = name
        rng = rng or np.random.default_rng()
        scale = np.sqrt(1.0 / in_features)
        self.W = rng.normal(0.0, scale, size=(in_features, out_features))
        self.b = np.zeros(out_features)
        self._f, self._df = ACTIVATIONS[activation]

    def forward(self, x, training: bool = False):
        z = x @ self.W + self.b
        return self._f(z), (x, z)

    def backward(self, dout, cache):
        x, z = cache
        dz = dout * self._df(self._f(z))
        dW = x.T @ dz
        db = dz.sum(axis=0)
        dx = dz @ self.W.T
        return dx, {f"{self.name}.W": dW, f"{self.name}.b": db}

    def params(self):
        return {f"{self.name}.W": self.W, f"{self.name}.b": self.b}

    def set_params(self, params):
        self.W = params[f"{self.name}.W"]
        self.b = params[f"{self.name}.b"]


class Dropout(Layer):
    def __init__(self, rate=0.3, rng=None):
        self.rate = rate
        self.rng = rng or np.random.default_rng()

    def forward(self, x, training: bool = False):
        if not training or self.rate <= 0:
            return x, None
        mask = (self.rng.random(x.shape) >= self.rate).astype(x.dtype) / (1.0 - self.rate)
        return x * mask, mask

    def backward(self, dout, cache):
        if cache is None:
            return dout, {}
        return dout * cache, {}

    def params(self):
        return {}


class LSTM(Layer):
    """Single-layer LSTM with full back-propagation through time.

    Gates are stacked in the order input, forget, cell, output.
    """

    def __init__(self, input_size, hidden_size, rng=None, name="lstm"):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.name = name
        rng = rng or np.random.default_rng()
        H = hidden_size
        self.Wx = rng.normal(0.0, np.sqrt(1.0 / input_size), size=(input_size, 4 * H))
        self.Wh = rng.normal(0.0, np.sqrt(1.0 / hidden_size), size=(hidden_size, 4 * H))
        self.b = np.zeros(4 * H)

    def forward(self, x, training: bool = False):
        """x: (N, T, input_size) -> (N, hidden_size) with the last hidden state."""
        n, t_steps, _ = x.shape
        H = self.hidden_size
        h = np.zeros((n, H))
        c = np.zeros((n, H))
        cache = []
        for t in range(t_steps):
            xt = x[:, t, :]
            z = xt @ self.Wx + h @ self.Wh + self.b
            z = z.reshape(n, 4, H)
            i = sigmoid(z[:, 0])
            f = sigmoid(z[:, 1])
            g = tanh(z[:, 2])
            o = sigmoid(z[:, 3])
            c_new = f * c + i * g
            h_new = o * tanh(c_new)
            cache.append((xt, h, c, i, f, g, o, c_new, h_new))
            h, c = h_new, c_new
        return h, cache

    def backward(self, dout, cache):
        n = dout.shape[0]
        H = self.hidden_size
        dh_next = dout.copy()
        dc_next = np.zeros((n, H))
        dWx = np.zeros_like(self.Wx)
        dWh = np.zeros_like(self.Wh)
        db = np.zeros_like(self.b)
        dxs = []

        for t in reversed(range(len(cache))):
            xt, h_prev, c_prev, i, f, g, o, c_cur, h_cur = cache[t]
            tanh_c = tanh(c_cur)
            do = dh_next * tanh_c
            # gradient of the loss w.r.t. the cell state at step t
            dc = dh_next * o * dtanh(tanh_c) + dc_next
            di = dc * g
            dg = dc * i
            df = dc * c_prev

            di = di * dsigmoid(i)
            df = df * dsigmoid(f)
            dg = dg * dtanh(g)
            do = do * dsigmoid(o)

            dz = np.stack([di, df, dg, do], axis=1).reshape(n, 4 * H)
            dWx += xt.T @ dz
            dWh += h_prev.T @ dz
            db += dz.sum(axis=0)
            dh_prev = dz @ self.Wh.T
            dc_next = dc * f  # gradient carried to c_{t-1}
            dh_next = dh_prev  # gradient carried to h_{t-1}
            dxs.append(dz @ self.Wx.T)

        dxs.reverse()
        return np.stack(dxs, axis=1), {f"{self.name}.Wx": dWx, f"{self.name}.Wh": dWh,
                                       f"{self.name}.b": db}

    def params(self):
        return {f"{self.name}.Wx": self.Wx, f"{self.name}.Wh": self.Wh, f"{self.name}.b": self.b}

    def set_params(self, params):
        self.Wx = params[f"{self.name}.Wx"]
        self.Wh = params[f"{self.name}.Wh"]
        self.b = params[f"{self.name}.b"]


class Sequential(Layer):
    """A simple feed-forward container of layers."""

    def __init__(self, layers):
        self.layers = list(layers)

    def forward(self, x, training: bool = False):
        caches = []
        out = x
        for layer in self.layers:
            out, cache = layer.forward(out, training=training)
            caches.append(cache)
        return out, caches

    def backward(self, dout, caches):
        grads = {}
        for layer, cache in zip(reversed(self.layers), reversed(caches)):
            dout, g = layer.backward(dout, cache)
            if g:
                grads.update(g)
        return dout, grads

    def params(self):
        out = {}
        for layer in self.layers:
            out.update(layer.params())
        return out

    def set_params(self, params):
        for layer in self.layers:
            layer.set_params(params)

    def zero_grad(self):
        pass


# ===========================================================================
# Loss
# ===========================================================================
def bce_with_logits(logits, y, pos_weight=None):
    """Numerically stable binary cross-entropy from logits.

    Returns (mean loss, d_logits).
    """
    z = logits.reshape(-1)
    t = y.reshape(-1).astype("float64")
    if pos_weight is not None:
        w = np.where(t > 0.5, float(pos_weight), 1.0)
    else:
        w = np.ones_like(t)
    loss = np.mean(w * (np.logaddexp(0.0, z) - t * z))
    p = sigmoid(z)
    d = (w * (p - t) / t.size).astype("float64")
    return float(loss), d.reshape(logits.shape)


def accuracy(logits, y, threshold=0.5):
    p = (sigmoid(logits.reshape(-1)) >= threshold).astype("float64")
    return float((p == y.reshape(-1)).mean())


# ===========================================================================
# Optimiser
# ===========================================================================
class Adam:
    def __init__(self, params: dict, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8,
                 weight_decay=0.0):
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, grads: dict, lr: float | None = None):
        self.t += 1
        lr = self.lr if lr is None else lr
        for k, g in grads.items():
            if k not in self.params:
                continue
            if self.weight_decay:
                g = g + self.weight_decay * self.params[k]
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * (g * g)
            m_hat = self.m[k] / (1 - self.beta1 ** self.t)
            v_hat = self.v[k] / (1 - self.beta2 ** self.t)
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def state_dict(self):
        return {"lr": self.lr, "t": self.t}


# ===========================================================================
# Model container
# ===========================================================================
class HybridCNNLSTM:
    """Hybrid CNN-LSTM flood classifier (the model used by the project).

    CNN branch  : 2-D convolutions over a spatial patch of antecedent
                   hydro-meteorological fields -> global average pooled vector.
    LSTM branch : recurrent processing of the 7-day antecedent time series.
    Fusion      : concatenation -> dense layers -> logit.
    """

    def __init__(self, spatial_shape, n_time_features, conv_channels=(16, 32),
                 lstm_hidden=32, dense_units=32, dropout=0.3, seed=42):
        rng = np.random.default_rng(seed)
        self.use_spatial = spatial_shape is not None
        self.use_temporal = n_time_features is not None
        if self.use_spatial:
            c, h, w = spatial_shape
            self.conv1 = Conv2D(c, conv_channels[0], kernel=3, padding="same", rng=rng, name="conv1")
            self.pool1 = MaxPool2D(2)
            self.conv2 = Conv2D(conv_channels[0], conv_channels[1], kernel=3, padding="same",
                                rng=rng, name="conv2")
            self.gap = GlobalAvgPool2D()
            self._layers = [self.conv1, self.pool1, self.conv2, self.gap]
        else:
            self._layers = []
        if self.use_temporal:
            self.lstm = LSTM(n_time_features, lstm_hidden, rng=rng, name="lstm")
            self._lstm_layer = self.lstm
        else:
            self._lstm_layer = None
        fusion = (conv_channels[1] if self.use_spatial else 0) + \
                 (lstm_hidden if self.use_temporal else 0)
        self.fc1 = Dense(fusion, dense_units, activation="relu", rng=rng, name="fc1")
        self.drop = Dropout(dropout, rng=rng)
        self.fc2 = Dense(dense_units, 1, activation="linear", rng=rng, name="fc2")
        self._head = [self.fc1, self.drop, self.fc2]
        self.config = {
            "spatial_shape": list(spatial_shape) if self.use_spatial else None,
            "n_time_features": int(n_time_features) if self.use_temporal else None,
            "conv_channels": list(conv_channels),
            "lstm_hidden": int(lstm_hidden),
            "dense_units": int(dense_units),
            "dropout": float(dropout),
            "seed": int(seed),
        }

    # -- forward / backward ---------------------------------------------
    def forward(self, spatial, temporal, training: bool = False, return_cache=True):
        """spatial: (N, C, H, W); temporal: (N, T, F) -> logits (N, 1)."""
        caches = []
        if self.use_spatial:
            x = spatial
            for layer in self._layers:
                x, cache = layer.forward(x, training=training)
                caches.append(cache)
            conv_feat = x
        else:
            conv_feat = np.zeros((len(temporal), 0))
        if self.use_temporal:
            h, lstm_cache = self._lstm_layer.forward(temporal, training=training)
        else:
            h = np.zeros((len(spatial), 0))
            lstm_cache = []
        fused = np.concatenate([conv_feat, h], axis=1)
        y = fused
        head_caches = []
        for layer in self._head:
            y, cache = layer.forward(y, training=training)
            head_caches.append(cache)
        if return_cache:
            return y, (caches, lstm_cache, head_caches, fused)
        return y

    def backward(self, dout, cache):
        caches, lstm_cache, head_caches, fused = cache
        # head
        d = dout
        head_grads = {}
        for layer, c in zip(reversed(self._head), reversed(head_caches)):
            d, g = layer.backward(d, c)
            head_grads.update(g)
        # split the fused gradient
        grads = {}
        if self.use_spatial:
            n_conv = self.conv2.out_channels
            dc = d[:, :n_conv]
            cnn_grads = {}
            for layer, c in zip(reversed(self._layers), reversed(caches)):
                dc, g = layer.backward(dc, c)
                cnn_grads.update(g)
            grads.update(cnn_grads)
        if self.use_temporal:
            n_lstm = self.lstm.hidden_size
            d_lstm = d[:, -n_lstm:] if self.use_spatial else d
            dx_t, lstm_grads = self._lstm_layer.backward(d_lstm, lstm_cache)
            grads.update(lstm_grads)
        grads.update(head_grads)
        return grads

    # -- parameters ------------------------------------------------------
    def params(self):
        out = {}
        if self.use_spatial:
            out.update(self.conv1.params())
            out.update(self.conv2.params())
        if self.use_temporal:
            out.update(self.lstm.params())
        out.update(self.fc1.params())
        out.update(self.fc2.params())
        return out

    def set_params(self, params):
        if self.use_spatial:
            self.conv1.set_params(params)
            self.conv2.set_params(params)
        if self.use_temporal:
            self.lstm.set_params(params)
        self.fc1.set_params(params)
        self.fc2.set_params(params)

    # -- persistence -----------------------------------------------------
    def save(self, path):
        path = Path(path)
        np.savez(path, **self.params())
        with open(path.with_suffix(".json"), "w") as f:
            json.dump(self.config, f, indent=2)

    @classmethod
    def load(cls, path):
        path = Path(path)
        data = np.load(path.with_suffix(".npz"))
        config = json.loads(path.with_suffix(".json").read_text())
        model = cls(
            spatial_shape=tuple(config["spatial_shape"]) if config.get("spatial_shape") else None,
            n_time_features=config.get("n_time_features"),
            conv_channels=tuple(config["conv_channels"]),
            lstm_hidden=config["lstm_hidden"],
            dense_units=config["dense_units"],
            dropout=config["dropout"],
            seed=config["seed"],
        )
        model.set_params({k: data[k] for k in data.files})
        return model

    def predict_proba(self, spatial, temporal, batch_size=4096):
        outs = []
        n = len(spatial)
        for i in range(0, n, batch_size):
            s = spatial[i:i + batch_size]
            t = temporal[i:i + batch_size]
            logits, _ = self.forward(s, t)
            outs.append(sigmoid(logits.reshape(-1)))
        return np.concatenate(outs) if outs else np.zeros(0)


# ===========================================================================
# Training helper
# ===========================================================================
def train_model(model, x_spatial, x_temporal, y, x_val_spatial=None, x_val_temporal=None,
                y_val=None, epochs=60, batch_size=64, lr=1e-3, pos_weight=None,
                patience=12, verbose=True, seed=0, lr_patience=6, lr_factor=0.5):
    """Train the hybrid CNN-LSTM with Adam, early stopping and LR decay."""
    rng = np.random.default_rng(seed)
    params = model.params()
    opt = Adam(params, lr=lr)
    n = len(y)
    best_loss = np.inf
    best_params = {k: v.copy() for k, v in params.items()}
    best_epoch = 0
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "lr": []}
    wait = 0
    lr_wait = 0
    current_lr = lr

    for epoch in range(1, epochs + 1):
        idx = rng.permutation(n)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n, batch_size):
            bidx = idx[start:start + batch_size]
            if len(bidx) < 2:
                continue
            s = x_spatial[bidx]
            t = x_temporal[bidx]
            yy = y[bidx]
            logits, cache = model.forward(s, t, training=True, return_cache=True)
            loss, dlogits = bce_with_logits(logits, yy, pos_weight=pos_weight)
            grads = model.backward(dlogits, cache)
            opt.step(grads, lr=current_lr)
            epoch_loss += loss
            n_batches += 1
        epoch_loss /= max(n_batches, 1)

        val_loss = np.nan
        val_acc = np.nan
        if x_val_spatial is not None:
            logits, _ = model.forward(x_val_spatial, x_val_temporal)
            val_loss, _ = bce_with_logits(logits, y_val, pos_weight=pos_weight)
            val_acc = accuracy(logits, y_val)

        history["train_loss"].append(epoch_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        if verbose:
            msg = f"  epoch {epoch:3d} | train loss {epoch_loss:.4f}"
            if not np.isnan(val_loss):
                msg += f" | val loss {val_loss:.4f} | val acc {val_acc * 100:.1f}%"
            msg += f" | lr {current_lr:.2e}"
            print(msg)

        monitor = val_loss if not np.isnan(val_loss) else epoch_loss
        if monitor < best_loss - 1e-5:
            best_loss = monitor
            best_params = {k: v.copy() for k, v in model.params().items()}
            best_epoch = epoch
            wait = 0
            lr_wait = 0
        else:
            wait += 1
            lr_wait += 1
            if lr_wait >= lr_patience:
                current_lr = max(current_lr * lr_factor, 1e-5)
                lr_wait = 0
            if wait >= patience:
                if verbose:
                    print(f"  early stopping at epoch {epoch} (best epoch {best_epoch})")
                break

    model.set_params(best_params)
    history["best_epoch"] = best_epoch
    history["best_val_loss"] = float(best_loss)
    return history


# ===========================================================================
# Gradient checking (used by tests/test_numpy_dl.py)
# ===========================================================================
def numerical_gradient(model, spatial, temporal, y, eps=1e-5, pos_weight=None):
    """Central-difference gradients of the loss w.r.t. every parameter."""
    grads = {}
    params = model.params()
    logits, _ = model.forward(spatial, temporal)
    for name in params:
        p = params[name]
        grad = np.zeros_like(p)
        it = np.nditer(p, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            original = p[idx]
            p[idx] = original + eps
            l1, _ = bce_with_logits(model.forward(spatial, temporal)[0], y, pos_weight)
            p[idx] = original - eps
            l2, _ = bce_with_logits(model.forward(spatial, temporal)[0], y, pos_weight)
            p[idx] = original
            grad[idx] = (l1 - l2) / (2 * eps)
            it.iternext()
        grads[name] = grad
    return grads
