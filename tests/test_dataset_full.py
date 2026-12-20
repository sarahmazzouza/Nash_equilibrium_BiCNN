"""Verifie les fichiers .npz de data/files (mini-datasets, dataset d'entrainement, jeux hors taille) :
cles, formes, absence de NaN, normalisation, x et y sur le simplexe, regret des etiquettes < 1e-8.
Les tests sont ignores s'il n'y a aucun fichier."""
import glob, os
import numpy as np
import pytest
from solvers.regret import regret_np

FILES = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "data", "files", "*.npz")))
KEYS = {"A", "B", "x", "y"}


@pytest.mark.skipif(not FILES, reason="aucun fichier dans data/files")
@pytest.mark.parametrize("path", FILES, ids=[os.path.basename(f) for f in FILES])
def test_fichier_dataset(path):
    d = np.load(path)
    assert KEYS <= set(d.files), f"cles manquantes : {KEYS - set(d.files)}"
    A, B, x, y = (d[k].astype(np.float64) for k in ("A", "B", "x", "y"))
    N, m, n = A.shape
    assert B.shape == (N, m, n) and x.shape == (N, m) and y.shape == (N, n)
    for arr in (A, B, x, y):
        assert np.isfinite(arr).all()
    # normalisation (moyenne 0, ecart-type 1) de chaque matrice
    assert np.abs(A.mean(axis=(1, 2))).max() < 1e-3 and np.abs(A.std(axis=(1, 2)) - 1).max() < 1e-3
    assert np.abs(B.mean(axis=(1, 2))).max() < 1e-3 and np.abs(B.std(axis=(1, 2)) - 1).max() < 1e-3
    # strategies sur le simplexe
    assert x.min() > -1e-6 and y.min() > -1e-6
    assert np.abs(x.sum(1) - 1).max() < 1e-5 and np.abs(y.sum(1) - 1).max() < 1e-5
    # etiquettes = equilibres (regret < 1e-8)
    worst = max(regret_np(A[i], B[i], x[i], y[i]) for i in range(N))
    assert worst < 1e-8, f"regret maximal des etiquettes : {worst:.2e}"