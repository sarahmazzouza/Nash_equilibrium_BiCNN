import sys, os, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from data.utils import epsilon_nash
from data.classics import CLASSICS, classic_normalized


def test_classics_are_equilibria():
    for name in CLASSICS:
        A, B, eqs = classic_normalized(name)
        for x, y in eqs:
            assert epsilon_nash(A, B, x, y) < 1e-12, name


def test_mini_dataset():
    files = glob.glob(os.path.join(os.path.dirname(__file__), "..", "data", "files", "mini_*.npz"))
    assert files
    for f in files:
        d = np.load(f)
        assert all(np.isfinite(d[k]).all() for k in d.files)
        assert set(d.files) == {"A", "B", "x", "y", "u1", "u2"}
        for i in range(len(d["A"])):
            A, B = d["A"][i].astype(float), d["B"][i].astype(float)
            assert abs(A.mean()) < 1e-5 and abs(A.std() - 1) < 1e-5
            assert abs(d["x"][i].sum() - 1) < 1e-5
            # float32 => tolérance 1e-4 sur le fichier (1e-8 vérifié avant sauvegarde)
            assert epsilon_nash(A, B, d["x"][i].astype(float), d["y"][i].astype(float)) < 1e-4
