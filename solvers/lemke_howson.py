import warnings
from itertools import cycle
import numpy as np
from nashpy.linalg import create_col_tableau, create_row_tableau
from data.utils import epsilon_nash

EPS_LABEL = 1e-8


def _lh_capped(A, B, label, max_pivots):
    """Algorithme de Lemke-Howson (même boucle que nashpy) avec un plafond de
    pivots : retourne (x, y) ou None si le plafond est atteint (cycle)."""
    col_tableau = create_col_tableau(A, True)
    row_tableau = create_row_tableau(B, True)
    if label in row_tableau.non_basic_variables:
        tableaux = cycle((row_tableau, col_tableau))
    else:
        tableaux = cycle((col_tableau, row_tableau))
    full_labels = col_tableau.labels
    entering = label
    for _ in range(max_pivots):
        entering = next(tableaux).pivot_and_drop_label(entering)
        current = col_tableau.non_basic_variables.union(row_tableau.non_basic_variables)
        if current == full_labels:
            x = row_tableau.to_strategy(col_tableau.non_basic_variables)
            y = col_tableau.to_strategy(row_tableau.non_basic_variables)
            return x, y
    return None  # condition d'arrêt : trop de pivots => on abandonne ce label


def _try(A, B, max_pivots):
    """Essaie tous les labels de départ ; retourne (x, y) valide ou None."""
    m, n = A.shape
    for label in range(m + n):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = _lh_capped(A, B, label, max_pivots)
        except Exception:
            continue
        if res is None:
            continue
        x, y = np.asarray(res[0], float), np.asarray(res[1], float)
        if x.shape != (m,) or y.shape != (n,) or not (np.isfinite(x).all() and np.isfinite(y).all()):
            continue
        if epsilon_nash(A, B, x, y) < EPS_LABEL:
            return x, y
    return None


def lemke_howson(A, B, max_pivots=None):
    """Retourne (x, y) ou None (cycle, plafond de pivots atteint, ε >= 1e-8).
    max_pivots : plafond par label (défaut 100*(m+n)).
    nashpy renvoie parfois un faux équilibre quand m > n : on résout alors le
    jeu transposé (joueurs échangés : B^T, A^T) et on retourne (x, y)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    m, n = A.shape
    cap = max_pivots or 100 * (m + n)
    T = lambda M: np.ascontiguousarray(M.T)
    orders = ["t", "d"] if m > n else ["d", "t"]
    for o in orders:
        if o == "d":
            sol = _try(A, B, cap)
            if sol is not None:
                return sol
        else:
            sol = _try(T(B), T(A), cap)
            if sol is not None:
                y, x = sol
                if epsilon_nash(A, B, x, y) < EPS_LABEL:
                    return x, y
    return None
