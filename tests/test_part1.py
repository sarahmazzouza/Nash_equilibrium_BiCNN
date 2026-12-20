import numpy as np, pytest
from solvers.regret import regret, epsilon_nash, regret_np
from solvers.support_enum import gauss_solve, support_enumeration

PF = np.array([[1., -1], [-1, 1]])
RPS = np.array([[0., -1, 1], [1, 0, -1], [-1, 1, 0]])
BDS_A, BDS_B = np.array([[2., 0], [0, 1]]), np.array([[1., 0], [0, 2]])
PD_A, PD_B = np.array([[-1., -3], [0, -2]]), np.array([[-1., 0], [-3, -2]])
SH_A = np.array([[0., 0, 1], [1, 0, 0], [0, 1, 0]])
SH_B = np.array([[0., 1, 0], [0, 0, 1], [1, 0, 0]])
U2, U3 = np.ones(2) / 2, np.ones(3) / 3
CLASSICS = [  # (A, B, x, y, nb_equilibres)
    (PF, -PF, U2, U2, 1), (RPS, -RPS, U3, U3, 1),
    (BDS_A, BDS_B, np.array([2/3, 1/3]), np.array([1/3, 2/3]), 3),
    (PD_A, PD_B, np.array([0., 1]), np.array([0., 1]), 1),
    (SH_A, SH_B, U3, U3, 1)]

@pytest.mark.parametrize("A,B,x,y,_", CLASSICS)
def test_regret_zero_on_equilibrium(A, B, x, y, _):
    assert regret(A, B, x, y) < 1e-12

def test_regret_positive_off_equilibrium():
    assert regret(PF, -PF, np.array([1., 0]), U2) > 0.1

def test_regret_torch_matches_numpy():
    import torch
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(4, 5)), rng.normal(size=(4, 5))
    x, y = rng.dirichlet(np.ones(4)), rng.dirichlet(np.ones(5))
    t = lambda v: torch.tensor(v)
    assert abs(float(regret(t(A), t(B), t(x), t(y))) - regret_np(A, B, x, y)) < 1e-12
    assert abs(float(epsilon_nash(t(A), t(B), t(x), t(y))) - epsilon_nash(A, B, x, y)) < 1e-12

def test_regret_perm():
    rng = np.random.default_rng(1)
    A, B = rng.normal(size=(4, 5)), rng.normal(size=(4, 5))
    x, y = rng.dirichlet(np.ones(4)), rng.dirichlet(np.ones(5))
    p, q = rng.permutation(4), rng.permutation(5)
    assert abs(regret_np(A, B, x, y) - regret_np(A[p][:, q], B[p][:, q], x[p], y[q])) < 1e-12

def test_gauss():
    rng = np.random.default_rng(2)
    for _ in range(100):
        k = rng.integers(2, 9)
        M, b = rng.normal(size=(k, k)), rng.normal(size=k)
        assert np.abs(gauss_solve(M, b) - np.linalg.solve(M, b)).max() < 1e-9
    assert gauss_solve(np.ones((3, 3)), np.ones(3)) is None

@pytest.mark.parametrize("A,B,x,y,nb", CLASSICS)
def test_support_enum_counts(A, B, x, y, nb):
    sols = support_enumeration(A, B)
    assert len(sols) == nb
    assert any(np.abs(s[0] - x).max() < 1e-6 and np.abs(s[1] - y).max() < 1e-6 for s in sols)

@pytest.mark.parametrize("A,B,x,y,_", CLASSICS)
def test_optimizer_classics(A, B, x, y, _):
    from solvers.regret_opt import solve_regret
    xs, ys, info = solve_regret(A, B)
    assert info["eps"] < 1e-6


def test_polish_snaps_to_exact_equilibrium():
    from solvers.support_enum import polish
    xs, ys = np.array([0.002, 0.998]), np.array([0.001, 0.999])  # sortie typique d'Adam
    q = polish(PD_A, PD_B, xs, ys)
    assert q is not None and epsilon_nash(PD_A, PD_B, *q) < 1e-12
    xm, ym = np.array([0.667, 0.333]), np.array([0.334, 0.666])   # equilibre mixte approche
    q = polish(BDS_A, BDS_B, xm, ym)
    assert q is not None and np.abs(q[0] - [2/3, 1/3]).max() < 1e-9