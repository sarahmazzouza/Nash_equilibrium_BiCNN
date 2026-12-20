import numpy as np
from .utils import normalize


def generate_game(m, n, dist, rng):
    """Retourne (A, B) normalisées, float64, de forme (m, n).
    dist : 'uniform' (U(0,1)) ou 'normal' (N(0,1)). A et B indépendantes.
    Retire un nouveau tirage si l'écart-type est < 1e-6."""
    if dist not in ("uniform", "normal"):
        raise ValueError("dist doit valoir 'uniform' ou 'normal'")
    while True:
        if dist == "uniform":
            A, B = rng.random((m, n)), rng.random((m, n))
        else:
            A, B = rng.standard_normal((m, n)), rng.standard_normal((m, n))
        try:
            return normalize(A), normalize(B)
        except ValueError:
            continue
