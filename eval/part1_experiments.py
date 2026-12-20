"""P2 : tableau de validation (T1), courbes de convergence (F1), warm start (T3).
Usage (depuis la racine nash/) :
    python -m eval.part1_experiments validate
    python -m eval.part1_experiments curves
    python -m eval.part1_experiments warmstart <dossier export_p2_p4> [combined|regret|gains] [n_jeux] [max_iter]
"""
import sys, time, csv
import numpy as np
from solvers.regret import normalize, epsilon_nash
from solvers.support_enum import support_enumeration
from solvers.regret_opt import solve_regret


def random_game(m, n, rng, dist):
    g = rng.uniform if dist == "uniform" else rng.normal
    f = (lambda: g(0, 1, (m, n)))
    return normalize(f()), normalize(f())


def validate(sizes=range(2, 9), n_games=50, enum_max=6, out="table_T1.csv"):
    rng = np.random.default_rng(42)
    rows = []
    for s in sizes:
        ok, ok_enum, t_opt, t_enum, match = 0, 0, [], [], 0
        for g in range(n_games):
            A, B = random_game(s, s, rng, "uniform" if g % 2 == 0 else "normal")
            t = time.perf_counter(); x, y, info = solve_regret(A, B)
            t_opt.append(1e3 * (time.perf_counter() - t))
            ok += info["eps"] < 1e-6
            if s <= enum_max:
                t = time.perf_counter(); sols = support_enumeration(A, B)
                t_enum.append(1e3 * (time.perf_counter() - t))
                ok_enum += len(sols) > 0 and all(epsilon_nash(A, B, *q) < 1e-6 for q in sols)
                match += any(np.abs(x - q[0]).max() < 1e-2 and np.abs(y - q[1]).max() < 1e-2
                             for q in sols)
        rows.append(dict(taille=f"{s}x{s}", opt_succes=ok / n_games,
                         opt_ms=np.median(t_opt),
                         enum_succes=ok_enum / n_games if s <= enum_max else "",
                         enum_ms=np.median(t_enum) if t_enum else "",
                         opt_proche_d_un_eq_enum=match / n_games if s <= enum_max else ""))
        print(rows[-1], flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)


def curves(sizes=(3, 6, 10), n_games=30, max_iter=1500, out="F1_convergence.png"):
    """Figure F1 : regret (echelle log) en fonction de l'iteration, mediane sur n_games jeux.
    Le plan demande 100 jeux et 3000 iterations ; les valeurs par defaut sont reduites pour
    aller vite (python -m eval.part1_experiments curves 100 3000 pour la version complete)."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(42)
    for s in sizes:
        H = []
        for g in range(n_games):
            A, B = random_game(s, s, rng, "uniform" if g % 2 == 0 else "normal")
            # tol_f=0 et pas d'arret anticipe : on force toutes les iterations (courbes alignees)
            _, _, info = solve_regret(A, B, tol_f=0.0, early_polish=False, max_iter=max_iter)
            H.append(info["history"])
            if (g + 1) % 5 == 0:
                print(f"  {s}x{s}: {g + 1}/{n_games} jeux", flush=True)
        med = np.maximum(np.median(np.array(H), axis=0), 1e-30)
        plt.semilogy(med, label=f"{s}x{s}")
        plt.savefig(out, dpi=200, bbox_inches="tight")   # sauvegarde apres chaque taille
    plt.xlabel("itération"); plt.ylabel(f"regret f (médiane, {n_games} jeux)")
    plt.legend(); plt.grid(alpha=.3); plt.savefig(out, dpi=200, bbox_inches="tight")
    print("figure ecrite :", out)


def warmstart(export_dir, variant="combined", n_games=50, max_iter=1000, out="table_T3.csv"):
    """Tableau T3 : iterations avec et sans warm start (dossier export_p2_p4 de P3).

    Lit test_{m}x{n}.npz (cles A, B) et pred_{variant}_{m}x{n}.npz (cles x, y).
    Optimiseur a UN seul redemarrage, avec l'arret anticipe par polissage (verification
    toutes les 10 iterations) : on compte le nombre d'iterations avant d'obtenir un
    equilibre exact (eps < 1e-6). Depart aleatoire contre depart sur la prediction du BiCNN."""
    import glob, os, re
    rows = []
    def _key(f):
        a, b = re.search(r"test_(\d+)x(\d+)\.npz", os.path.basename(f)).groups()
        return (int(a), int(b))
    for tf in sorted(glob.glob(os.path.join(export_dir, "test_*x*.npz")), key=_key):
        size = re.search(r"test_(\d+x\d+)\.npz", os.path.basename(tf)).group(1)
        pf = os.path.join(export_dir, f"pred_{variant}_{size}.npz")
        if not os.path.exists(pf):
            print("pas de prediction pour", size); continue
        T, P = np.load(tf), np.load(pf)
        N = min(n_games, len(T["A"]))
        cold, warm, eps_pred = [], [], []
        for i in range(N):
            A, B = normalize(T["A"][i].astype(float)), normalize(T["B"][i].astype(float))
            x0, y0 = P["x"][i].astype(float), P["y"][i].astype(float)
            eps_pred.append(epsilon_nash(A, B, x0, y0))
            kw = dict(n_restarts=1, max_iter=max_iter, early_polish=True, check_every=10)
            _, _, c = solve_regret(A, B, **kw)
            _, _, w = solve_regret(A, B, x0=x0, y0=y0, **kw)
            cold.append(c["iters"] if c["eps"] < 1e-6 else np.nan)
            warm.append(w["iters"] if w["eps"] < 1e-6 else np.nan)
            if (i + 1) % 10 == 0:
                print(f"  {size}: {i + 1}/{N} jeux", flush=True)
        cold, warm = np.array(cold, float), np.array(warm, float)
        both = ~np.isnan(cold) & ~np.isnan(warm)
        rows.append(dict(taille=size, variante=variant, n_jeux=N,
                         eps_prediction_median=np.median(eps_pred),
                         froid_succes=1 - np.isnan(cold).mean(), froid_iters_mediane=np.nanmedian(cold),
                         chaud_succes=1 - np.isnan(warm).mean(), chaud_iters_mediane=np.nanmedian(warm),
                         chaud_plus_rapide=(warm[both] < cold[both]).mean() if both.any() else np.nan))
        print(rows[-1], flush=True)
    if rows:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "warmstart":
        # warmstart <dossier> [variante] [n_jeux] [max_iter]
        a = sys.argv[2:]
        warmstart(a[0], a[1] if len(a) > 1 else "combined",
                  int(a[2]) if len(a) > 2 else 50, int(a[3]) if len(a) > 3 else 1000,
                  out=f"table_T3_{a[1] if len(a) > 1 else 'combined'}.csv")
    elif cmd == "curves":
        # curves [n_jeux] [max_iter]
        a = sys.argv[2:]
        curves(n_games=int(a[0]) if a else 30, max_iter=int(a[1]) if len(a) > 1 else 1500)
    else:
        validate()