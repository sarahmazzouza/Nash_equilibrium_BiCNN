"""Regression : nashpy bouclait indefiniment sur ce jeu 6x6 avec le label de depart 0.
Le plafond de pivots de solvers/lemke_howson.py doit passer au label suivant."""
import os
import numpy as np
from solvers.lemke_howson import lemke_howson
from solvers.regret import epsilon_nash_np


def test_lh_ne_bloque_pas_sur_le_jeu_6x6_fautif():
    d = np.load(os.path.join(os.path.dirname(__file__), "data", "lh_bug_6x6.npz"))
    A, B = d["A"].astype(float), d["B"].astype(float)
    res = lemke_howson(A, B)            # si le plafond de pivots manque, ce test ne termine pas
    assert res is not None
    assert epsilon_nash_np(A, B, *res) < 1e-8
