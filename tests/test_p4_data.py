"""P4 : jeux de test hors taille (formes, normalisation, pas de NaN, regret des étiquettes)."""
import os

import numpy as np
import pytest

from eval.common import OOD_RECTS, OOD_SQUARES, load_test
from solvers.regret import regret_np


@pytest.mark.parametrize("m,n", OOD_SQUARES + OOD_RECTS)
def test_ood_set(m, n):
    d = load_test(m, n)
    N = len(d["A"])
    assert N == 200
    assert d["A"].shape == d["B"].shape == (N, m, n)
    assert d["x"].shape == (N, m) and d["y"].shape == (N, n)
    assert all(np.isfinite(v).all() for v in d.values())
    for k in ("A", "B"):
        assert np.abs(d[k].mean((1, 2))).max() < 1e-5
        assert np.abs(d[k].std((1, 2)) - 1).max() < 1e-5
    assert np.allclose(d["x"].sum(
        1), 1, atol=1e-5) and np.allclose(d["y"].sum(1), 1, atol=1e-5)
    assert max(regret_np(d["A"][i], d["B"][i], d["x"]
               [i], d["y"][i]) for i in range(N)) < 1e-8


@pytest.mark.parametrize("size", ["2x2", "3x3"])
def test_mini_labels_regret(size):
    d = np.load(os.path.join(os.path.dirname(__file__),
                "..", "data", "files", f"mini_{size}.npz"))
    A, B, x, y = (d[k].astype(np.float64) for k in ("A", "B", "x", "y"))
    assert max(regret_np(A[i], B[i], x[i], y[i]) for i in range(len(A))) < 1e-8
