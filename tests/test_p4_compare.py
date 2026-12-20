"""P4 : optimiseur / énumération / Lemke-Howson sur les mêmes jeux, et calcul des métriques."""
import numpy as np
import pytest

from data.generator import generate_game
from eval.metrics import game_metrics, summarize
from solvers.lemke_howson import lemke_howson
from solvers.regret import epsilon_nash_np
from solvers.regret_opt import solve_regret
from solvers.support_enum import support_enumeration


def in_list(sol, sols):
    return any(np.abs(sol[0] - s[0]).max() < 1e-5 and np.abs(sol[1] - s[1]).max() < 1e-5
               for s in sols)


@pytest.mark.parametrize("m,n", [(2, 2), (3, 3), (4, 4), (3, 5), (5, 3)])
def test_three_methods_agree(m, n):
    rng = np.random.default_rng(7)
    for i in range(3):
        A, B = generate_game(m, n, "uniform" if i % 2 else "normal", rng)
        sols = support_enumeration(A, B)
        lh = lemke_howson(A, B)
        assert lh is not None and in_list(lh, sols)
        x, y, info = solve_regret(A, B)
        if info["eps"] < 1e-6:          # l'optimiseur n'est pas garanti à 100 %
            assert epsilon_nash_np(A, B, x, y) < 1e-6


def test_metrics_zero_on_label():
    A, B = generate_game(4, 4, "normal", np.random.default_rng(0))
    x, y = lemke_howson(A, B)
    eps, err, rel = game_metrics(A, B, x, y, x @ A @ y, x @ B @ y)
    assert eps < 1e-8 and err == 0 and rel == 0


def test_summarize_counts_failures():
    s = summarize([(0.0, 0.0, 0.0, 1.0), (0.04, 0.1, 0.1, 3.0), (np.nan, np.nan, np.nan, 2.0)])
    assert s["n_jeux"] == 3 and s["echecs"] == 1 and s["temps_ms"] == 2.0
    assert abs(s["succes_5e2"] - 2 / 3) < 1e-12 and abs(s["succes_1e6"] - 1 / 3) < 1e-12
