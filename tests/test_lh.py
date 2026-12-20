import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from data.generator import generate_game
from data.utils import epsilon_nash
from solvers.lemke_howson import lemke_howson


def test_lh_random_games():
    rng = np.random.default_rng(42)
    for i in range(50):
        m, n = rng.integers(2, 7, size=2)
        A, B = generate_game(int(m), int(n), "uniform" if i % 2 else "normal", rng)
        sol = lemke_howson(A, B)
        assert sol is not None
        assert epsilon_nash(A, B, *sol) < 1e-8
