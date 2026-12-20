import torch

try:                                               # dans le dépôt commun : le fichier de P2
    from solvers.regret import regret_torch
except ImportError:                                # dans Colab : copie identique
    def regret_torch(A, B, x, y):
        Ay = torch.einsum('...mn,...n->...m', A, y)
        xB = torch.einsum('...m,...mn->...n', x, B)
        v1 = (x * Ay).sum(-1, keepdim=True)
        v2 = (xB * y).sum(-1, keepdim=True)
        return (torch.relu(Ay - v1) ** 2).sum(-1) + (torch.relu(xB - v2) ** 2).sum(-1)


def gains_loss(A, B, x, y, u1, u2):
    # perte de la thèse : (x^T A y - u1)^2 + (x^T B y - u2)^2, moyenne sur le lot
    g1 = torch.einsum('bm,bmn,bn->b', x, A, y)
    g2 = torch.einsum('bm,bmn,bn->b', x, B, y)
    return ((g1 - u1) ** 2 + (g2 - u2) ** 2).mean()


def regret_loss(A, B, x, y):
    return regret_torch(A, B, x, y).mean()


def combined_loss(A, B, x, y, u1, u2, lam=1.0):
    return gains_loss(A, B, x, y, u1, u2) + lam * regret_loss(A, B, x, y)


def compute_loss(variant, A, B, x, y, u1, u2, lam=1.0):
    if variant == 'gains':
        return gains_loss(A, B, x, y, u1, u2)
    if variant == 'regret':
        return regret_loss(A, B, x, y)
    if variant == 'combined':
        return combined_loss(A, B, x, y, u1, u2, lam)
    raise ValueError(variant)
