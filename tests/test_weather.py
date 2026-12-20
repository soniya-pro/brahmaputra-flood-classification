"""
Tests for weather_experiment.py.  Run after niger_data.py::

    python tests/test_weather.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import flood_experiment as X                                     # noqa: E402
import weather_experiment as W                                   # noqa: E402

FAILURES = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILURES.append(name)


def main():
    _, _, _, s = X.load()
    flood = s["flood"].to_numpy()
    cells = s["cell_j"].to_numpy(), s["cell_i"].to_numpy()
    before, _ = W.inputs(2020)
    check("history of test rows equals the climatology", np.allclose(
        before[flood == 2020, W.HISTORY, 2, 2],
        X.full_climatology(2020)[cells][flood == 2020], atol=1e-6))

    maps = W._maps()                       # scramble one flood, then look who notices
    rng = np.random.default_rng(0)
    for changed in (2020, 2019):
        saved = maps["flood"].copy()
        own = maps["season"] == changed
        maps["flood"][own] = rng.random(maps["flood"][own].shape) < 0.5
        W.history.cache_clear()
        after, _ = W.inputs(2020)
        same = np.array([np.array_equal(after[flood == f], before[flood == f]) for f in X.NAMES])
        maps["flood"][:] = saved
        W.history.cache_clear()
        if changed == 2020:
            check("labels of the held-out flood reach no input", bool(same.all()))
        else:
            own_flood = np.array(list(X.NAMES)) == 2019
            check("a training flood reaches the inputs of the other floods only",
                  bool((same == own_flood).all()))
    sp, tp = W.inputs(2020)
    changed = sp.copy()
    changed[:, [W.RAIN, W.SOIL]] += 1
    check("the version without weather does not read the weather", np.array_equal(
        W.table(sp, tp, False), W.table(changed, tp + 1, False)))
    if FAILURES:
        print(f"{len(FAILURES)} TEST(S) FAILED: {FAILURES}")
        return 1
    print("ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
