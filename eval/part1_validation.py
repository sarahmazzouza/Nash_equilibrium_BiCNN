"""Validation de la Partie I, 4 niveaux du plan (section 11, tache 4).

    python -m eval.part1_validation 1        # 5 jeux classiques
    python -m eval.part1_validation 2        # 200 jeux 2x2, 3x3, 4x4 (vs enumeration)
    python -m eval.part1_validation 3        # 100 jeux 5x5..10x10 (vs Lemke-Howson)
    python -m eval.part1_validation 4        # 20 jeux 15x15 et 20x20
    python -m eval.part1_validation all      # tout, ecrit table_validation_niveaux.csv
"""
import sys, time, csv
import numpy as np
from solvers.regret import normalize, epsilon_nash
from solvers.support_enum import support_enumeration
from solvers.regret_opt import solve_regret

try:
    from solvers.lemke_howson import lemke_howson   # fourni par P1
except Exception:
    lemke_howson = None


def random_game(m, n, rng, dist):
    g = rng.uniform if dist == "uniform" else rng.normal
    return normalize(g(0, 1, (m, n))), normalize(g(0, 1, (m, n)))


def _games(m, n, N, seed):
    rng = np.random.default_rng(seed)
    return [random_game(m, n, rng, "uniform" if i % 2 == 0 else "normal") for i in range(N)]


def _timed(f, *a, **k):
    t = time.perf_counter(); r = f(*a, **k)
    return r, 1e3 * (time.perf_counter() - t)


def niveau1():
    from tests.test_part1 import CLASSICS
    noms = ["pile_ou_face", "pierre_feuille_ciseaux", "bataille_des_sexes",
            "dilemme_du_prisonnier", "shapley"]
    rows = []
    for nom, (A, B, x, y, nb) in zip(noms, CLASSICS):
        xs, ys, info = solve_regret(A, B)
        sols = support_enumeration(A, B)
        is_eq = any(np.abs(xs - s[0]).max() < 1e-3 and np.abs(ys - s[1]).max() < 1e-3 for s in sols)
        rows.append(dict(niveau=1, jeu=nom, eps=info["eps"], nb_eq_enum=len(sols),
                         opt_ok=info["eps"] < 1e-6, opt_egal_un_eq_enum=is_eq))
        print(rows[-1], flush=True)
    return rows


def niveau2(N=200):
    rows = []
    for s in (2, 3, 4):
        ok = proche = 0; eps = []; t_o = []
        for A, B in _games(s, s, N, seed=100 + s):
            (x, y, info), t = _timed(solve_regret, A, B)
            sols = support_enumeration(A, B)
            ok += info["eps"] < 1e-6; eps.append(info["eps"]); t_o.append(t)
            proche += any(np.abs(x - q[0]).max() < 1e-2 and np.abs(y - q[1]).max() < 1e-2 for q in sols)
        rows.append(dict(niveau=2, taille=f"{s}x{s}", n_jeux=N, succes_eps_1e6=ok / N,
                         proche_d_un_eq_enum=proche / N, eps_median=np.median(eps),
                         opt_ms_median=np.median(t_o)))
        print(rows[-1], flush=True)
    return rows


def niveau3(N=100, sizes=(5, 6, 7, 8, 9, 10), lh_timeout=3.0, max_blocages=5):
    """LH tourne dans un processus separe (eval/lh_runner.py) : s'il depasse le delai on le tue.
    Apres max_blocages blocages sur une taille, on arrete d'appeler LH pour cette taille."""
    from eval.lh_runner import LHRunner
    runner = LHRunner(lh_timeout) if lemke_howson is not None else None
    rows = []
    try:
        for s in sizes:
            ok = lh_ok = lh_to = lh_tested = 0; eps = []; t_o = []; t_lh = []
            use_lh = runner is not None
            for g, (A, B) in enumerate(_games(s, s, N, seed=200 + s)):
                (x, y, info), t = _timed(solve_regret, A, B)
                ok += info["eps"] < 1e-6; eps.append(info["eps"]); t_o.append(t)
                if use_lh:
                    t0 = time.perf_counter()
                    r, timed_out = runner.solve(A, B)
                    lh_tested += 1
                    if timed_out:
                        lh_to += 1
                        print(f"  [LH bloque sur le jeu {g} en {s}x{s} : > {lh_timeout}s, processus relance]", flush=True)
                        if lh_to >= max_blocages:
                            use_lh = False
                            print(f"  [LH arrete pour {s}x{s} apres {max_blocages} blocages]", flush=True)
                    else:
                        t_lh.append(1e3 * (time.perf_counter() - t0))
                        lh_ok += (r is not None) and epsilon_nash(A, B, *r) < 1e-6
                if (g + 1) % 25 == 0:
                    print(f"  {s}x{s}: {g + 1}/{N} jeux", flush=True)
            rows.append(dict(niveau=3, taille=f"{s}x{s}", n_jeux=N, succes_eps_1e6=ok / N,
                             eps_median=np.median(eps), opt_ms_median=np.median(t_o),
                             lh_succes=lh_ok / lh_tested if lh_tested else "",
                             lh_jeux_testes=lh_tested, lh_blocages=lh_to,
                             lh_ms_median=np.median(t_lh) if t_lh else ""))
            print(rows[-1], flush=True)
    finally:
        if runner is not None:
            runner.close()
    return rows


def niveau4(N=20, sizes=(15, 20)):
    rows = []
    for s in sizes:
        ok = 0; eps = []; t_o = []
        for A, B in _games(s, s, N, seed=300 + s):
            (x, y, info), t = _timed(solve_regret, A, B)
            ok += info["eps"] < 1e-6; eps.append(info["eps"]); t_o.append(t)
        rows.append(dict(niveau=4, taille=f"{s}x{s}", n_jeux=N, succes_eps_1e6=ok / N,
                         eps_median=np.median(eps), eps_p90=np.percentile(eps, 90),
                         opt_ms_median=np.median(t_o)))
        print(rows[-1], flush=True)
    return rows


def main(which="all", out="table_validation_niveaux.csv"):
    fs = {"1": niveau1, "2": niveau2, "3": niveau3, "4": niveau4}
    rows = []
    for k in (fs if which == "all" else [which]):
        rows += fs[k]()
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out if which == "all" else f"table_niveau{which}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")