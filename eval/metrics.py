"""P4 : métriques communes (plan, section 8), toutes sur matrices normalisées."""
import numpy as np
from solvers.regret import epsilon_nash_np


def game_metrics(A, B, x, y, u1, u2):
    """(eps, erreur absolue sur les gains, erreur relative |d|/max(|u|, 0.1)) d'un jeu."""
    A, B, x, y = (np.asarray(v, np.float64) for v in (A, B, x, y))
    d1, d2 = abs(x @ A @ y - u1), abs(x @ B @ y - u2)
    return (epsilon_nash_np(A, B, x, y), (d1 + d2) / 2,
            (d1 / max(abs(u1), 0.1) + d2 / max(abs(u2), 0.1)) / 2)


def summarize(rows):
    """rows : tableau (n_jeux, 4) = eps, err_gain, err_rel, ms. Un échec vaut eps = NaN."""
    r = np.asarray(rows, float)
    eps = r[:, 0]
    ok = eps[~np.isnan(eps)]
    q = lambda v, f: float(f(v)) if len(v) else float("nan")
    return dict(
        n_jeux=len(r), echecs=int(np.isnan(eps).sum()),
        eps_median=q(ok, np.median), eps_p90=q(ok, lambda v: np.percentile(v, 90)),
        succes_1e6=float((eps < 1e-6).mean()), succes_1e2=float((eps < 1e-2).mean()),
        succes_5e2=float((eps < 5e-2).mean()),
        err_gain=q(r[~np.isnan(eps), 1], np.mean), err_gain_rel=q(r[~np.isnan(eps), 2], np.mean),
        temps_ms=float(np.median(r[:, 3])))
