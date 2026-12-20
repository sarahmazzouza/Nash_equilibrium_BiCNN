"""P4 : tableaux T1 à T4 et figures F1 à F3 dans results/.

    python -m eval.figures      # après python -m eval.benchmark

T1 et T3 reprennent les résultats de P2, T2 et T4 viennent de benchmark.csv,
F1 est la figure de P2, F2 et F3 sont recalculées à partir des modèles de P3.
"""
from solvers.regret import epsilon_nash_np
from eval.common import (OUT, ROOT, VARIANTS, load_checkpoint, load_model,
                         load_split_test, load_test, predict)
from data.generator import generate_game
import numpy as np
import matplotlib.pyplot as plt
import csv
import os
import shutil

import matplotlib
matplotlib.use("Agg")


PART1 = os.path.join(ROOT, "results", "part1")


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fmt(v):
    try:
        x = float(v)
    except ValueError:
        return v
    if x != x:
        return "-"
    if x != 0 and abs(x) < 1e-3:
        return f"{x:.1e}"
    return f"{x:.3f}".rstrip("0").rstrip(".")


def save_table(name, title, rows, md):
    with open(os.path.join(OUT, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    keys = list(rows[0])
    md += [f"## {title}", "", "| " +
           " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(fmt(r[k]) for k in keys) + " |" for r in rows]
    md.append("")


def tables():
    md = ["# Tableaux P4", ""]
    save_table("T1_validation_partie1", "T1 - validation de la Partie I",
               read(os.path.join(PART1, "table_T1.csv")), md)

    bench = read(os.path.join(OUT, "benchmark.csv"))
    groups = ["2-6", "hors taille 7-10", "rectangles"]
    cols = ("methode", "taille", "n_jeux", "eps_median", "eps_p90", "succes_1e6",
            "succes_1e2", "succes_5e2", "err_gain", "temps_ms")
    t2 = [{k: r[k] for k in cols}
          for g in groups for r in bench if r["taille"] == g]
    save_table("T2_comparaison", "T2 - comparaison des méthodes", t2, md)

    t3 = [r for v in ("combined", "regret")
          for r in read(os.path.join(PART1, f"table_T3_{v}.csv"))]
    save_table("T3_warm_start",
               "T3 - warm start (itérations, 1 départ, 50 jeux)", t3, md)

    names = {"BiCNN gains": "gains seuls (thèse)", "BiCNN regret": "regret seul",
             "BiCNN combined": "combinée"}
    t4 = [dict(taille=g, perte=names[r["methode"]], eps_median=r["eps_median"],
               succes_5e2=r["succes_5e2"], err_gain=r["err_gain"])
          for g in groups for r in bench if r["taille"] == g and r["methode"] in names]
    lam = load_checkpoint("combined")["lam"]
    save_table("T4_ablation",
               f"T4 - ablation de la perte (combinée : lambda = {lam:g})", t4, md)
    with open(os.path.join(OUT, "tableaux.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))


def fig_f2(n_games=200):
    models = {v: load_model(v) for v in VARIANTS}
    sizes = list(range(2, 11))
    curves = {k: [] for k in ["aléatoire", "uniforme"] +
              [f"BiCNN {v}" for v in VARIANTS]}
    rng = np.random.default_rng(2025)
    for s in sizes:
        split = load_split_test(s, s) if s <= 6 else None
        if split is not None:
            A, B = split["A"], split["B"]
        elif s <= 6:
            games = [generate_game(s, s, "uniform" if i % 2 == 0 else "normal", rng)
                     for i in range(n_games)]
            A, B = np.stack([g[0] for g in games]), np.stack(
                [g[1] for g in games])
        else:
            d = load_test(s, s)
            A, B = d["A"][:n_games], d["B"][:n_games]
        N = len(A)
        preds = {"aléatoire": (rng.dirichlet(np.ones(s), N), rng.dirichlet(np.ones(s), N)),
                 "uniforme": (np.full((N, s), 1 / s), np.full((N, s), 1 / s))}
        preds.update({f"BiCNN {v}": predict(m, A, B)
                     for v, m in models.items()})
        for k, (x, y) in preds.items():
            curves[k].append(
                np.median([epsilon_nash_np(A[i], B[i], x[i], y[i]) for i in range(N)]))
    plt.figure(figsize=(8, 4.8))
    for k, v in curves.items():
        plt.semilogy(sizes, v, "--" if k in ("aléatoire",
                     "uniforme") else "-", marker="o", label=k)
    plt.axvspan(6.5, 10.5, color="grey", alpha=.1,
                label="jamais vu à l'entraînement")
    plt.xlabel("taille n x n")
    plt.ylabel("eps-Nash médian")
    plt.grid(alpha=.3)
    plt.legend(ncol=2, fontsize=8)
    plt.savefig(os.path.join(OUT, "F2_eps_vs_taille.png"),
                dpi=200, bbox_inches="tight")
    plt.close()


def fig_f3():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for v in VARIANTS:
        h = load_checkpoint(v)["hist"]
        ax[0].semilogy(h["epoch"], h["train_loss"], label=v)
        ax[1].semilogy(h["epoch"], h["val_eps"], label=v)
    ax[0].set_title("Perte d'entraînement (échelles différentes)")
    ax[1].set_title("eps-Nash médian de validation")
    for a in ax:
        a.set_xlabel("époque")
        a.grid(alpha=.3)
        a.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "F3_apprentissage.png"), dpi=200)
    plt.close()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tables()
    fig_f2()
    fig_f3()
    shutil.copy(os.path.join(PART1, "F1_convergence.png"),
                os.path.join(OUT, "F1_convergence.png"))
    print("tableaux et figures dans", OUT)
