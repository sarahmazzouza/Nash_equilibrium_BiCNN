"""Fonctions utilitaires de P1 (copies locales en attendant regret.py de P2).
Signatures identiques à la section 8 du plan."""
import numpy as np


def normalize(M):
    """Centrée-réduite : (M - moyenne) / écart-type. Lève ValueError si std < 1e-6."""
    M = np.asarray(M, dtype=np.float64)
    s = M.std()
    if s < 1e-6:
        raise ValueError("écart-type < 1e-6 : jeu rejeté")
    return (M - M.mean()) / s


def epsilon_nash(A, B, x, y):
    """max( max_i (Ay)_i - xAy , max_j (xB)_j - xBy )."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    x, y = np.asarray(x, float), np.asarray(y, float)
    u1, u2 = x @ A @ y, x @ B @ y
    return float(max((A @ y).max() - u1, (x @ B).max() - u2))
