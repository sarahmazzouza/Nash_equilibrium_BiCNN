"""Partie I : minimisation du regret avec x = softmax(theta), y = softmax(phi), Adam.

Les R redemarrages sont optimises EN PARALLELE dans un meme tenseur (Adam agit
element par element, donc c'est strictement equivalent a R optimisations
independantes, mais beaucoup plus rapide).
"""
import numpy as np
import torch
from .regret import regret_torch, epsilon_nash_torch, epsilon_nash_np, regret_np
from .support_enum import polish


def solve_regret(A, B, x0=None, y0=None, n_restarts=30, lr=0.3, max_iter=3000,
                 tol_f=1e-13, eps_target=1e-6, seed=42, early_polish=True, check_every=100):
    """-> (x, y, info). Si x0/y0 donnes, le redemarrage 0 part de
    theta0 = log(x0 + 1e-6) ; les autres restent aleatoires (n_restarts=1 pour
    un warm start pur).  info: f, eps, iters (iterations effectuees),
    iters_to_eps (1ere iteration ou eps < eps_target, None sinon), history
    (min des regrets a chaque iteration), best_restart."""
    A = torch.as_tensor(np.asarray(A), dtype=torch.float64)
    B = torch.as_tensor(np.asarray(B), dtype=torch.float64)
    m, n = A.shape
    g = torch.Generator().manual_seed(seed)
    R = n_restarts
    n_small = min(8, R)
    scale = torch.ones(R, 1, dtype=torch.float64)
    scale[:n_small] = 0.1                       # N(0, 0.1^2) puis N(0, 1)
    theta = torch.randn(R, m, generator=g, dtype=torch.float64) * scale
    phi = torch.randn(R, n, generator=g, dtype=torch.float64) * scale
    if x0 is not None and y0 is not None:
        theta[0] = torch.log(torch.as_tensor(np.asarray(x0), dtype=torch.float64) + 1e-6)
        phi[0] = torch.log(torch.as_tensor(np.asarray(y0), dtype=torch.float64) + 1e-6)
    theta.requires_grad_(True); phi.requires_grad_(True)
    opt = torch.optim.Adam([theta, phi], lr=lr)
    Ab, Bb = A.expand(R, m, n), B.expand(R, m, n)

    An, Bn = A.numpy(), B.numpy()
    history, iters_to_eps, found = [], None, None
    it = 0
    for it in range(1, max_iter + 1):
        opt.zero_grad()
        x, y = torch.softmax(theta, -1), torch.softmax(phi, -1)
        f = regret_torch(Ab, Bb, x, y)           # (R,)
        fmin = f.min().item()
        history.append(fmin)
        with torch.no_grad():
            if iters_to_eps is None and epsilon_nash_torch(Ab, Bb, x, y).min().item() < eps_target:
                iters_to_eps = it
        if fmin < tol_f:
            break
        # arret anticipe : toutes les check_every iterations on polit les redemarrages
        # deja proches (f < 1e-3) ; des qu'un equilibre exact (eps < eps_target) sort, on s'arrete
        if early_polish and it % check_every == 0:
            for r in sorted(torch.nonzero(f.detach() < 1e-3).flatten().tolist(),
                            key=lambda r: f[r].item()):
                xr, yr = x[r].detach().numpy(), y[r].detach().numpy()
                q = polish(An, Bn, xr, yr)
                if q is not None and epsilon_nash_np(An, Bn, *q) < eps_target:
                    found = (epsilon_nash_np(An, Bn, *q), q[0], q[1], True, r)
                    break
            if found is not None:
                break
        f.sum().backward()                       # restarts independants
        opt.step()
    with torch.no_grad():
        x, y = torch.softmax(theta, -1), torch.softmax(phi, -1)
        f = regret_torch(Ab, Bb, x, y)
        order = torch.argsort(f).tolist()
    if found is not None:
        eps, xb, yb, polished, b = found
        info = dict(f=float(regret_np(An, Bn, xb, yb)), eps=eps, iters=it,
                    iters_to_eps=iters_to_eps, history=np.array(history),
                    best_restart=b, polished=True)
        return xb, yb, info
    # On essaie chaque redemarrage (du plus petit regret au plus grand) : tel quel,
    # puis apres polissage exact du support. On garde le plus petit epsilon.
    best = None
    for r in order:
        xr, yr = x[r].numpy(), y[r].numpy()
        cands = [(epsilon_nash_np(An, Bn, xr, yr), xr, yr, False, r)]
        if cands[0][0] >= eps_target:
            q = polish(An, Bn, xr, yr)
            if q is not None:
                cands.append((epsilon_nash_np(An, Bn, *q), q[0], q[1], True, r))
        c = min(cands, key=lambda t: t[0])
        if best is None or c[0] < best[0]:
            best = c
        if best[0] < eps_target:
            break
    eps, xb, yb, polished, b = best
    info = dict(f=float(regret_np(An, Bn, xb, yb)), eps=eps, iters=it,
                iters_to_eps=iters_to_eps, history=np.array(history),
                best_restart=b, polished=polished)
    return xb, yb, info