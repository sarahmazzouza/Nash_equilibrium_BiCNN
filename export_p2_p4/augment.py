import torch


def permute_batch(A, B, x, y, gen):
    # permutation indépendante (lignes + colonnes) pour chaque jeu du lot ; x et y permutés de la même façon
    b, m, n = A.shape
    dev = A.device
    pr = torch.rand(b, m, generator=gen).argsort(1).to(dev)          # nouvelle ligne i = ancienne ligne pr[i]
    pc = torch.rand(b, n, generator=gen).argsort(1).to(dev)
    idx = torch.arange(b, device=dev)[:, None, None]
    A, B = A[idx, pr[:, :, None], pc[:, None, :]], B[idx, pr[:, :, None], pc[:, None, :]]
    return A, B, x.gather(1, pr), y.gather(1, pc)
