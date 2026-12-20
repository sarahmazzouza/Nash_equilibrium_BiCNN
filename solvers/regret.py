"""Fonction de regret f(x, y), epsilon-Nash et normalisation.
Fichier a livrer EN PREMIER a P3 et P4.

f(x, y) = sum_i max(0, (Ay)_i - x^T A y)^2 + sum_j max(0, (x^T B)_j - x^T B y)^2

- regret(A, B, x, y): dispatch automatique numpy / torch.
- Version torch : differentiable, accepte un lot (A: (b,m,n), x: (b,m), y: (b,n))
  et renvoie un tenseur de forme (b,) ; sans lot, un scalaire. Le dtype suit
  les entrees (float32 pour le reseau, float64 pour l'optimiseur).
  Pour la perte : regret(A, B, x_hat, y_hat).mean()
"""
import numpy as np

try:
    import torch
except Exception:  # torch absent ou casse : la version numpy reste utilisable
    torch = None


# numpy
def regret_np(A, B, x, y):
    A, B, x, y = (np.asarray(v, dtype=np.float64) for v in (A, B, x, y))
    Ay, xB = A @ y, x @ B
    v1, v2 = x @ Ay, xB @ y
    return float(np.sum(np.maximum(0.0, Ay - v1) ** 2)
                 + np.sum(np.maximum(0.0, xB - v2) ** 2))


def epsilon_nash_np(A, B, x, y):
    A, B, x, y = (np.asarray(v, dtype=np.float64) for v in (A, B, x, y))
    Ay, xB = A @ y, x @ B
    return float(max(Ay.max() - x @ Ay, xB.max() - xB @ y))


# torch
def regret_torch(A, B, x, y):
    Ay = torch.einsum('...mn,...n->...m', A, y)
    xB = torch.einsum('...m,...mn->...n', x, B)
    v1 = (x * Ay).sum(-1, keepdim=True)
    v2 = (xB * y).sum(-1, keepdim=True)
    return (torch.relu(Ay - v1) ** 2).sum(-1) + (torch.relu(xB - v2) ** 2).sum(-1)


def epsilon_nash_torch(A, B, x, y):
    Ay = torch.einsum('...mn,...n->...m', A, y)
    xB = torch.einsum('...m,...mn->...n', x, B)
    v1 = (x * Ay).sum(-1)
    v2 = (xB * y).sum(-1)
    return torch.maximum(Ay.max(-1).values - v1, xB.max(-1).values - v2)


# dispatch
def _is_torch(*args):
    return torch is not None and any(isinstance(a, torch.Tensor) for a in args)


def regret(A, B, x, y):
    return regret_torch(A, B, x, y) if _is_torch(A, B, x, y) else regret_np(A, B, x, y)


def epsilon_nash(A, B, x, y):
    return (epsilon_nash_torch(A, B, x, y) if _is_torch(A, B, x, y)
            else epsilon_nash_np(A, B, x, y))


def normalize(M, tol=1e-6):
    """Centre-reduit : (M - moyenne) / ecart-type. Leve ValueError si std < tol."""
    M = np.asarray(M)
    s = M.std()
    if s < tol:
        raise ValueError("matrice quasi constante (ecart-type < %g)" % tol)
    return (M - M.mean()) / s


def support(p, thr=1e-3):
    """Indices du support d'une strategie mixte (le softmax n'atteint jamais 0)."""
    return np.where(np.asarray(p) > thr)[0]
