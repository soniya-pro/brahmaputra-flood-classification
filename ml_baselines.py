"""
ml_baselines.py
===============
Classical machine-learning baselines implemented in pure NumPy.

Scikit-learn cannot be used on this machine: Windows Smart App Control
blocks the compiled extension modules of ``sklearn.linear_model``,
``sklearn.tree`` and ``sklearn.ensemble``::

    ImportError: DLL load failed while importing _argkmin_classmode:
    An Application Control policy has blocked this file.

The three baselines below therefore reproduce the standard estimators with
NumPy only:

    LogisticRegressionND   L2-regularised logistic regression, Adam optimiser,
                           optional class weights (scikit-learn compatible
                           decision function)
    KNNClassifier          k-nearest neighbours on standardised features using
                           a scipy cKDTree
    RandomForestND        bootstrap-aggregated CART trees, Gini impurity,
                           random feature sub-sampling

Two reference baselines show how much skill needs no weather input at all:

    CellClimatology        how often each grid cell flooded in the training
                           dates
    persistence_scores     the last earlier observation of the same cell

Run the self-test with::

    python ml_baselines.py
"""

from __future__ import annotations

import numpy as np


# ===========================================================================
# Logistic regression
# ===========================================================================
class LogisticRegressionND:
    """Binary logistic regression trained with Adam."""

    def __init__(self, C=1.0, max_iter=500, tol=1e-6, seed=0, class_weight=None):
        self.C = C
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self.class_weight = class_weight
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, X, y):
        X = np.asarray(X, dtype="float64")
        y = np.asarray(y, dtype="float64").reshape(-1)
        n, d = X.shape
        if self.class_weight == "balanced":
            n_pos = max(y.sum(), 1.0)
            n_neg = max(n - y.sum(), 1.0)
            w = np.where(y > 0.5, n / (2 * n_pos), n / (2 * n_neg))
        else:
            w = np.ones(n)

        # augment with the bias term
        Xb = np.hstack([X, np.ones((n, 1))])
        theta = np.zeros(d + 1)
        m = np.zeros_like(theta)
        v = np.zeros_like(theta)
        lr = 1.0 / max(self.C, 1e-6)
        prev = np.inf

        for t in range(1, self.max_iter + 1):
            z = Xb @ theta
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
            grad = Xb.T @ (w * (p - y)) / n
            grad[:-1] += (1.0 / (self.C * n)) * theta[:-1]   # L2 on the weights only
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad ** 2
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            theta -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            if t % 25 == 0:
                loss = -np.mean(w * (np.logaddexp(0, z) - y * z)) + \
                    np.sum(theta[:-1] ** 2) / (2 * self.C * n)
                if abs(prev - loss) < self.tol:
                    break
                prev = loss
        self.coef_ = theta[:-1]
        self.intercept_ = theta[-1]
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype="float64") @ self.coef_ + self.intercept_

    def predict_proba(self, X):
        z = self.decision_function(X)
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
        return np.column_stack([1 - p, p])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


# ===========================================================================
# k-nearest neighbours
# ===========================================================================
class KNNClassifier:
    """k-NN classifier with a KD-tree neighbour search."""

    def __init__(self, n_neighbors=15, weights="distance"):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self._x = None
        self._y = None
        self._tree = None

    def fit(self, X, y):
        from scipy.spatial import cKDTree
        self._x = np.asarray(X, dtype="float64")
        self._y = np.asarray(y, dtype="int64")
        self._tree = cKDTree(self._x)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype="float64")
        k = min(self.n_neighbors, len(self._x))
        dist, idx = self._tree.query(X, k=k)
        if dist.ndim == 1:
            dist, idx = dist[:, None], idx[:, None]
        neigh_y = self._y[idx]                       # (n, k)
        if self.weights == "distance":
            w = 1.0 / np.maximum(dist, 1e-9)
        else:
            w = np.ones_like(dist)
        num = (neigh_y * w).sum(axis=1)
        den = w.sum(axis=1)
        p1 = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)
        return np.column_stack([1 - p1, p1])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


# ===========================================================================
# Random forest
# ===========================================================================
class _Node:
    __slots__ = ("feature", "threshold", "left", "right", "value", "n")

    def __init__(self):
        self.feature = None
        self.threshold = None
        self.left = None
        self.right = None
        self.value = 0.0
        self.n = 0


class DecisionTreeND:
    """CART classification tree with Gini impurity and axis-aligned splits."""

    def __init__(self, max_depth=8, min_samples_leaf=10, max_features="sqrt",
                 n_thresholds=16, seed=0):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_thresholds = n_thresholds
        self.rng = np.random.default_rng(seed)
        self.root = None
        self.n_features_ = 0

    # -- tree building ---------------------------------------------------
    def _gini(self, p):
        return 1.0 - p * p - (1 - p) * (1 - p)

    def _best_split(self, X, y):
        n = len(y)
        parent_gini = self._gini(y.mean())
        best = (0.0, None, None)
        n_feat = X.shape[1]
        if self.max_features == "sqrt":
            max_feat = max(1, int(np.sqrt(n_feat)))
        elif self.max_features is None:
            max_feat = n_feat
        else:
            max_feat = int(self.max_features)
        feats = self.rng.choice(n_feat, size=min(max_feat, n_feat), replace=False)
        for f in feats:
            values = X[:, f]
            order = np.argsort(values, kind="mergesort")
            v_sorted = values[order]
            y_sorted = y[order]
            n_pos_sorted = np.cumsum(y_sorted)
            # candidate split positions
            step = max(1, n // (self.n_thresholds * 4))
            positions = np.arange(self.min_samples_leaf, n - self.min_samples_leaf, step)
            if len(positions) == 0:
                continue
            left_pos = n_pos_sorted[positions - 1]
            right_pos = n_pos_sorted[-1] - left_pos
            left_n = positions
            right_n = n - positions
            left_p = left_pos / np.maximum(left_n, 1)
            right_p = right_pos / np.maximum(right_n, 1)
            gain = parent_gini - (left_n * self._gini(left_p) + right_n * self._gini(right_p)) / n
            k = int(np.argmax(gain))
            if gain[k] > best[0]:
                thr = 0.5 * (v_sorted[positions[k] - 1] + v_sorted[positions[k]])
                best = (float(gain[k]), int(f), float(thr))
        return best

    def _build(self, X, y, depth):
        node = _Node()
        node.n = len(y)
        node.value = float(y.mean())
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf or \
                len(np.unique(y)) == 1:
            return node
        gain, feature, thr = self._best_split(X, y)
        if feature is None or gain <= 1e-9:
            return node
        mask = X[:, feature] <= thr
        if mask.sum() < self.min_samples_leaf or (~mask).sum() < self.min_samples_leaf:
            return node
        node.feature = feature
        node.threshold = thr
        node.left = self._build(X[mask], y[mask], depth + 1)
        node.right = self._build(X[~mask], y[~mask], depth + 1)
        return node

    def fit(self, X, y):
        X = np.asarray(X, dtype="float64")
        y = np.asarray(y, dtype="float64")
        self.n_features_ = X.shape[1]
        self.root = self._build(X, y, 0)
        return self

    def _predict_one(self, node, x):
        while node.feature is not None:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.value

    def predict_proba(self, X):
        X = np.asarray(X, dtype="float64")
        return np.array([self._predict_one(self.root, x) for x in X])


class RandomForestND:
    """Bootstrap-aggregated CART trees (random forest)."""

    def __init__(self, n_estimators=40, max_depth=8, min_samples_leaf=10,
                 max_features="sqrt", subsample=1.0, seed=0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.subsample = subsample
        self.seed = seed
        self.trees_ = []

    def fit(self, X, y):
        X = np.asarray(X, dtype="float64")
        y = np.asarray(y, dtype="float64")
        rng = np.random.default_rng(self.seed)
        n = len(y)
        self.trees_ = []
        for t in range(self.n_estimators):
            if self.subsample < 1.0:
                idx = rng.choice(n, size=int(self.subsample * n), replace=True)
            else:
                idx = rng.integers(0, n, size=n)
            tree = DecisionTreeND(max_depth=self.max_depth,
                                  min_samples_leaf=self.min_samples_leaf,
                                  max_features=self.max_features,
                                  seed=self.seed + t)
            tree.fit(X[idx], y[idx])
            self.trees_.append(tree)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype="float64")
        preds = np.array([tree.predict_proba(X) for tree in self.trees_])
        return preds.mean(axis=0)


# ===========================================================================
# Reference baselines
# ===========================================================================
class CellClimatology:
    """Flood frequency of each grid cell in the training samples.

    Cells never seen in training get the training flood fraction.
    """

    def fit(self, cells, y):
        sums, counts = {}, {}
        for cell, label in zip(map(tuple, cells), np.asarray(y, dtype="float64")):
            sums[cell] = sums.get(cell, 0.0) + label
            counts[cell] = counts.get(cell, 0) + 1
        self.frequency_ = {cell: sums[cell] / counts[cell] for cell in sums}
        self.prior_ = float(np.mean(y))
        return self

    def seen(self, cells):
        return np.array([tuple(c) in self.frequency_ for c in cells])

    def predict_proba(self, cells):
        return np.array([self.frequency_.get(tuple(c), self.prior_) for c in cells])


def persistence_scores(cells, dates, y, max_age_days=14):
    """Label of the same cell on its most recent strictly earlier date.

    If several sensors observed the cell on that date their mean is used.
    Samples with no observation within ``max_age_days`` are NaN.
    """
    days = np.asarray(dates, dtype="datetime64[D]").astype("int64")
    history = {}
    for cell, day, label in zip(map(tuple, cells), days, np.asarray(y, dtype="float64")):
        history.setdefault(cell, {}).setdefault(int(day), []).append(label)
    out = np.full(len(days), np.nan)
    for i, (cell, day) in enumerate(zip(map(tuple, cells), days)):
        earlier = [d for d in history[cell] if d < day and day - d <= max_age_days]
        if earlier:
            out[i] = np.mean(history[cell][max(earlier)])
    return out


# ===========================================================================
# Self test
# ===========================================================================
def _self_test():
    rng = np.random.default_rng(0)
    # linearly separable
    X = rng.normal(size=(400, 2))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    lr = LogisticRegressionND(C=1.0).fit(X, y)
    acc_lr = (lr.predict(X) == y).mean()
    knn = KNNClassifier(n_neighbors=5).fit(X, y)
    acc_knn = (knn.predict(X) == y).mean()
    rf = RandomForestND(n_estimators=15, max_depth=6).fit(X, y)
    acc_rf = (rf.predict_proba(X) >= 0.5).astype(int)
    acc_rf = (acc_rf == y).mean()
    print(f"self-test (linearly separable): LR {acc_lr:.3f} | kNN {acc_knn:.3f} | RF {acc_rf:.3f}")
    assert acc_lr > 0.95 and acc_knn > 0.9 and acc_rf > 0.9

    # class weighting must improve the minority class recall
    Xb = np.vstack([rng.normal(loc=[-2, 0], scale=0.6, size=(300, 2)),
                    rng.normal(loc=[2, 0], scale=0.6, size=(60, 2))])
    yb = np.array([0] * 300 + [1] * 60)
    lr_plain = LogisticRegressionND().fit(Xb, yb)
    lr_bal = LogisticRegressionND(class_weight="balanced").fit(Xb, yb)
    rec_plain = (lr_plain.predict(Xb)[yb == 1] == 1).mean()
    rec_bal = (lr_bal.predict(Xb)[yb == 1] == 1).mean()
    print(f"self-test (imbalance): recall plain {rec_plain:.3f} | balanced {rec_bal:.3f}")
    assert rec_bal >= rec_plain

    print("baseline self-test passed")


if __name__ == "__main__":
    _self_test()
