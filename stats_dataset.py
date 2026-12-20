"""Mesure le taux d'échec de Lemke-Howson et la part d'équilibres purs.
Usage : python stats_dataset.py"""
import numpy as np
from data.generator import generate_game
from solvers.lemke_howson import lemke_howson

rng = np.random.default_rng(42)
print("taille  loi      échecs   équilibres purs")
for s in (2, 3, 4, 5, 6):
    for dist in ("uniform", "normal"):
        N, fail, pure = 100, 0, 0
        for _ in range(N):
            A, B = generate_game(s, s, dist, rng)
            sol = lemke_howson(A, B)
            if sol is None:
                fail += 1
            elif sol[0].max() > 1 - 1e-6 and sol[1].max() > 1 - 1e-6:
                pure += 1
        print(f"{s}x{s}    {dist:8s} {fail:3d}/{N}   {pure/(N-fail):.0%}")
