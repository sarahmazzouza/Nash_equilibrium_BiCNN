"""5 jeux classiques, équilibres écrits à la main (non calculés).
CLASSICS[nom] = dict(A, B, equilibria=[(x, y), ...]) avec A, B brutes.
Utiliser classic_normalized(nom) pour les matrices normalisées."""
import numpy as np
from .utils import normalize

_t = 1 / 3
_A_pfc = np.array([[1., -1.], [-1., 1.]])
_A_pfs = np.array([[0., -1., 1.], [1., 0., -1.], [-1., 1., 0.]])

CLASSICS = {
    "pile_ou_face": dict(
        A=_A_pfc, B=-_A_pfc,
        equilibria=[(np.array([.5, .5]), np.array([.5, .5]))]),
    "pierre_feuille_ciseaux": dict(
        A=_A_pfs, B=-_A_pfs,
        equilibria=[(np.full(3, _t), np.full(3, _t))]),
    "bataille_des_sexes": dict(
        A=np.array([[2., 0.], [0., 1.]]), B=np.array([[1., 0.], [0., 2.]]),
        equilibria=[(np.array([1., 0.]), np.array([1., 0.])),
                    (np.array([0., 1.]), np.array([0., 1.])),
                    (np.array([2/3, 1/3]), np.array([1/3, 2/3]))]),
    "dilemme_du_prisonnier": dict(
        A=np.array([[-1., -3.], [0., -2.]]), B=np.array([[-1., 0.], [-3., -2.]]),
        equilibria=[(np.array([0., 1.]), np.array([0., 1.]))]),
    "shapley": dict(
        A=np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]),
        B=np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]]),
        equilibria=[(np.full(3, _t), np.full(3, _t))]),
}


def classic_normalized(name):
    """(A, B, equilibria) avec A, B normalisées (équilibres inchangés)."""
    g = CLASSICS[name]
    return normalize(g["A"]), normalize(g["B"]), g["equilibria"]
