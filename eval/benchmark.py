"""P4 : comparaison de toutes les méthodes -> results/benchmark.csv (tableaux T2 et T4).

    python -m eval.benchmark               # complet (long : environ 15 à 30 min sur CPU)
    python -m eval.benchmark --quick       # essai rapide, écrit dans benchmark_quick.csv
    python -m eval.benchmark --add-30      # ajoute seulement la ligne « BiCNN + 30 départs »
    python -m eval.benchmark --only 7x7    # une seule taille (ou --only 2-6), résultats cumulés

Les résultats par jeu sont gardés dans results/raw*/ : on peut lancer taille par taille.
"""
import argparse
import csv
import glob
import os
import time

import numpy as np
import torch

from data.generator import generate_game
from eval.common import (OUT, OOD_RECTS, OOD_SQUARES, VARIANTS, best_variant,
                         load_model, load_split_test, load_test, predict)
from eval.metrics import game_metrics, summarize
from solvers.lemke_howson import lemke_howson
from solvers.regret_opt import solve_regret
from solvers.support_enum import support_enumeration

NAN = float("nan")
SEED_IN_DIST = 2024        # seulement si data/files/train_*.npz est absent


def in_dist_games(per_size):
    """25 tailles (2..6)^2 : le test 10 % de P3 (per_size=None : les 80 jeux de chaque taille).
    Sans ces fichiers, jeux neufs de mêmes lois, étiquettes Lemke-Howson."""
    split = [load_split_test(m, n) for m in range(2, 7) for n in range(2, 7)]
    if all(d is not None for d in split):
        return [{k: v[:per_size] for k, v in d.items()} for d in split]
    print("data/files/train_*.npz absent : jeux 2-6 neufs")
    per_size = per_size or 40
    rng = np.random.default_rng(SEED_IN_DIST)
    out = []
    for m in range(2, 7):
        for n in range(2, 7):
            games = []
            while len(games) < per_size:
                A, B = generate_game(m, n, "uniform" if len(
                    games) % 2 == 0 else "normal", rng)
                sol = lemke_howson(A, B)
                if sol is not None:
                    x, y = sol
                    games.append(
                        dict(A=A, B=B, x=x, y=y, u1=x @ A @ y, u2=x @ B @ y))
            out.append({k: np.stack([g[k] for g in games]) for k in games[0]})
    return out


def row(d, i, x, y, ms):
    if x is None:
        return (NAN, NAN, NAN, ms)
    return (*game_metrics(d["A"][i], d["B"][i], x, y, d["u1"][i], d["u2"][i]), ms)


def timed(f, *a, **k):
    t = time.perf_counter()
    r = f(*a, **k)
    return r, 1e3 * (time.perf_counter() - t)


NEW = "BiCNN + 30 départs"   # prédiction « regret seul », puis optimiseur complet


def bicnn_30(d, x, y, n_opt):
    rows = []
    for i in range(min(n_opt, len(d["A"]))):
        (xs, ys, _), ms = timed(solve_regret, d["A"][i], d["B"][i], x0=x[i], y0=y[i],
                                n_restarts=30, check_every=10)
        rows.append(row(d, i, xs, ys, ms))
    return rows


def add_30(tags, raw, out_path, n_ood, n_opt):
    """Calcule la nouvelle ligne et l'ajoute à benchmark.csv sans toucher aux lignes existantes."""
    net = load_model("regret")
    res = {}
    for tag in tags:
        if tag == "2-6":
            continue
        m, n = map(int, tag.split("x"))
        d = {k: v[:n_ood] for k, v in load_test(m, n).items()}
        x, y = predict(net, d["A"], d["B"])
        res[tag] = bicnn_30(d, x, y, n_opt)
        os.makedirs(raw, exist_ok=True)
        f = os.path.join(raw, tag + ".npz")
        old = dict(np.load(f)) if os.path.exists(f) else {}
        old[NEW] = np.array(res[tag])
        np.savez(f, **old)
        print(f"{tag} termine", flush=True)
    for name, sizes in (("hors taille 7-10", OOD_SQUARES), ("rectangles", OOD_RECTS)):
        if all(f"{m}x{n}" in res for m, n in sizes):
            res[name] = sum((res[f"{m}x{n}"] for m, n in sizes), [])
    with open(out_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if not (r["methode"] == NEW and r["taille"] in res)]
    rows += [dict(methode=NEW, taille=t, **summarize(r)) for t, r in res.items()]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("ecrit :", out_path)


def run_block(d, models, best, n_opt, n_enum, extra=False):
    """d : jeux d'une même taille. -> {méthode: [(eps, err, err_rel, ms), ...]}"""
    A, B = d["A"], d["B"]
    N, m, n = A.shape
    res = {}
    rng = np.random.default_rng(42)
    xr, yr = rng.dirichlet(np.ones(m), N), rng.dirichlet(np.ones(n), N)
    res["aleatoire"] = [row(d, i, xr[i], yr[i], 0.0) for i in range(N)]
    res["uniforme"] = [
        row(d, i, np.full(m, 1 / m), np.full(n, 1 / n), 0.0) for i in range(N)]

    preds = {}
    for v, net in models.items():
        (x, y), ms = timed(predict, net, A, B)
        preds[v] = (x, y)
        res[f"BiCNN {v}"] = [row(d, i, x[i], y[i], ms / N) for i in range(N)]

    lh = []
    for i in range(N):
        sol, ms = timed(lemke_howson, A[i], B[i])
        lh.append(row(d, i, *(sol if sol is not None else (None, None)), ms))
    res["Lemke-Howson"] = lh

    opt = {"optimiseur 30 departs": [], "optimiseur 1 depart aleatoire": [],
           "optimiseur 1 depart warm start": []}
    for i in range(min(n_opt, N)):
        x0, y0 = preds[best][0][i], preds[best][1][i]
        for name, kw in (("optimiseur 30 departs", {}),
                         ("optimiseur 1 depart aleatoire",
                          dict(n_restarts=1, check_every=10)),
                         ("optimiseur 1 depart warm start",
                          dict(n_restarts=1, check_every=10, x0=x0, y0=y0))):
            (x, y, _), ms = timed(solve_regret, A[i], B[i], **kw)
            opt[name].append(row(d, i, x, y, ms))
    res.update(opt)
    if extra:                    # hors taille et rectangles seulement
        res[NEW] = bicnn_30(d, *preds["regret"], n_opt)

    if max(m, n) <= 8 and n_enum:          # plan : énumération exacte jusqu'à 8x8
        en = []
        for i in range(min(n_enum, N)):
            sols, ms = timed(support_enumeration, A[i], B[i])
            x, y = sols[0] if sols else (None, None)
            en.append(row(d, i, x, y, ms))
        res["enumeration"] = en
    return res


def write_csv(raw_dir, out_path):
    groups = {}
    for f in sorted(glob.glob(os.path.join(raw_dir, "*.npz"))):
        tag = os.path.splitext(os.path.basename(f))[0]
        groups[tag] = dict(np.load(f))
    pooled = dict(groups)
    for name, sizes in (("hors taille 7-10", OOD_SQUARES), ("rectangles", OOD_RECTS)):
        parts = [groups[f"{m}x{n}"] for m, n in sizes if f"{m}x{n}" in groups]
        if len(parts) == len(sizes):       # regroupement seulement si toutes les tailles sont là
            keys = set.intersection(*(set(p) for p in parts))
            pooled[name] = {k: np.concatenate(
                [p[k] for p in parts]) for k in sorted(keys)}
    rows = []
    for tag, res in pooled.items():
        for method, r in res.items():
            rows.append(dict(methode=method, taille=tag, **summarize(r)))
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("ecrit :", out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", help="2-6, 7x7, 8x8, 9x9, 10x10, 6x9 ou 8x10")
    ap.add_argument("--add-30", action="store_true", help="ajouter la ligne BiCNN + 30 départs")
    a = ap.parse_args()
    torch.set_num_threads(1)
    # jeux par bloc : (réseau et LH, optimiseur, énumération)
    per_in, n_opt_in, n_enum_in = (4, 1, 1) if a.quick else (None, 8, 8)
    n_ood, n_opt, n_enum = (20, 3, 1) if a.quick else (200, 50, 10)
    suffix = "_quick" if a.quick else ""
    raw = os.path.join(OUT, "raw" + suffix)
    os.makedirs(raw, exist_ok=True)

    models = {v: load_model(v) for v in VARIANTS}
    best = best_variant()
    print("warm start avec la variante :", best)

    tags = ["2-6"] + [f"{m}x{n}" for m, n in OOD_SQUARES + OOD_RECTS]
    if a.only:
        if a.only not in tags:
            ap.error(f"--only doit valoir : {', '.join(tags)}")
        tags = [a.only]
    if a.add_30:
        add_30(tags, raw, os.path.join(OUT, f"benchmark{suffix}.csv"), n_ood, n_opt)
        return
    for tag in tags:
        t = time.time()
        if tag == "2-6":
            blocks = [run_block(d, models, best, n_opt_in, n_enum_in)
                      for d in in_dist_games(per_in)]
            res = {k: sum((b[k] for b in blocks), []) for k in blocks[0]}
        else:
            m, n = map(int, tag.split("x"))
            d = {k: v[:n_ood] for k, v in load_test(m, n).items()}
            res = run_block(d, models, best, n_opt, n_enum, extra=True)
        np.savez(os.path.join(raw, tag + ".npz"), **
                 {k: np.array(v) for k, v in res.items()})
        print(f"{tag} termine en {time.time() - t:.0f} s", flush=True)
    write_csv(raw, os.path.join(OUT, f"benchmark{suffix}.csv"))


if __name__ == "__main__":
    main()