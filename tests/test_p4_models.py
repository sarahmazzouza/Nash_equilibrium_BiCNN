"""P4 : modèles de P3 (formes, sommes à 1, prédictions reproductibles)."""
import os

import numpy as np
import pytest
import torch

from eval.common import EXPORT, VARIANTS, BiCNN, load_model, load_test, predict

SHAPES = [(s, s) for s in range(2, 11)] + [(6, 9), (9, 6), (8, 10), (2, 6)]


@pytest.mark.parametrize("m,n", SHAPES)
def test_bicnn_shapes(m, n):
    with torch.no_grad():
        x, y = BiCNN().eval()(torch.randn(3, 2, m, n))
    assert x.shape == (3, m) and y.shape == (3, n)
    assert (x >= 0).all() and (y >= 0).all()
    assert torch.allclose(x.sum(-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(y.sum(-1), torch.ones(3), atol=1e-5)


@pytest.mark.parametrize("variant", VARIANTS)
def test_saved_model_matches_export(variant):
    d = load_test(7, 7)
    p = np.load(os.path.join(EXPORT, f"pred_{variant}_7x7.npz"))
    x, y = predict(load_model(variant), d["A"], d["B"])
    assert np.abs(x - p["x"]).max() < 1e-4
    assert np.abs(y - p["y"]).max() < 1e-4
