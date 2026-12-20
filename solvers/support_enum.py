"""Enumeration des supports avec pivot de Gauss (pivot partiel) fait maison."""
from itertools import combinations
import numpy as np


def gauss_solve(M, b, pivot_tol=1e-12):
    """Resout M z = b par elimination de Gauss avec pivot partiel.
    Renvoie None si un pivot est < pivot_tol (systeme singulier)."""
    M = np.array(M, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    n = len(b)
    for c in range(n):
        p = c + int(np.argmax(np.abs(M[c:, c])))
        if abs(M[p, c]) < pivot_tol:
            return None
        if p != c:
            M[[c, p]] = M[[p, c]]
            b[[c, p]] = b[[p, c]]
        for r in range(c + 1, n):
            f = M[r, c] / M[c, c]
            if f != 0.0:
                M[r, c:] -= f * M[c, c:]
                b[r] -= f * b[c]
    z = np.zeros(n)
    for r in range(n - 1, -1, -1):
        z[r] = (b[r] - M[r, r + 1:] @ z[r + 1:]) / M[r, r]
    return z


def _indiff_system(C, k):
    """[[C, -1], [1...1, 0]] z = [0..0, 1]  ->  z = (p, v) avec C p = v 1, sum p = 1."""
    M = np.zeros((k + 1, k + 1))
    M[:k, :k] = C
    M[:k, k] = -1.0
    M[k, :k] = 1.0
    rhs = np.zeros(k + 1)
    rhs[k] = 1.0
    return M, rhs


def solve_on_support(A, B, I, J, tol=1e-9, pivot_tol=1e-12):
    """Equilibre dont les supports sont exactement inclus dans I (joueur 1) et J
    (joueur 2), |I| = |J| = k. Renvoie (x, y) ou None si impossible."""
    m, n = A.shape
    k = len(I)
    I, J = list(I), list(J)
    # y_J : A[I,J] y_J = v1 1
    M, r = _indiff_system(A[np.ix_(I, J)], k)
    z = gauss_solve(M, r, pivot_tol)
    if z is None:
        return None
    yJ, v1 = z[:k], z[k]
    # x_I : x_I^T B[I,J] = v2 1  <=>  B[I,J]^T x_I = v2 1
    M, r = _indiff_system(B[np.ix_(I, J)].T, k)
    z = gauss_solve(M, r, pivot_tol)
    if z is None:
        return None
    xI, v2 = z[:k], z[k]
    if yJ.min() < -tol or xI.min() < -tol:
        return None
    x = np.zeros(m); x[I] = np.clip(xI, 0, None); x /= x.sum()
    y = np.zeros(n); y[J] = np.clip(yJ, 0, None); y /= y.sum()
    # aucune strategie hors support ne depasse v1 (resp. v2)
    if (A @ y).max() > v1 + tol or (x @ B).max() > v2 + tol:
        return None
    return x, y


def polish(A, B, x, y, thresholds=(1e-1, 3e-2, 1e-2, 1e-3, 1e-4, 1e-5)):
    """Lit les supports de (x, y) (seuil sur les probabilites du softmax) puis
    resout exactement les conditions d'indifference sur ces supports.
    Renvoie (x, y) exact ou None. A utiliser apres l'optimiseur."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    for thr in thresholds:
        I, J = np.where(np.asarray(x) > thr)[0], np.where(np.asarray(y) > thr)[0]
        if len(I) == 0 or len(I) != len(J):
            continue
        q = solve_on_support(A, B, I, J)
        if q is not None:
            return q
    # repli : les k plus grandes probabilites de chaque joueur, k = 1...
    # (cas ou les seuils donnent des supports de tailles differentes)
    x, y = np.asarray(x), np.asarray(y)
    for k in range(1, min(len(x), len(y)) + 1):
        q = solve_on_support(A, B, np.argsort(-x)[:k], np.argsort(-y)[:k])
        if q is not None:
            return q
    return None


def support_enumeration(A, B, tol=1e-9, pivot_tol=1e-12, max_k=None):
    """Tous les equilibres (x, y) isoles, dedoublonnes. Exact jusqu'a ~8x8."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    m, n = A.shape
    sols = []
    for k in range(1, min(m, n, max_k or 10 ** 9) + 1):
        for I in combinations(range(m), k):
            I = list(I)
            for J in combinations(range(n), k):
                J = list(J)
                q = solve_on_support(A, B, I, J, tol, pivot_tol)
                if q is None:
                    continue
                x, y = q
                if not any(np.abs(x - s[0]).max() < 1e-6 and np.abs(y - s[1]).max() < 1e-6
                           for s in sols):
                    sols.append((x, y))
    return sols