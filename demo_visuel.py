"""Démonstration de soutenance complète : 5 scènes (à placer à la racine nash/).

    python demo_j.py            # fenêtre interactive
    python demo_j.py --export   # images, PDF et resultats.txt dans results/demo/

    Flèches gauche/droite : changer de scène      P : pause / reprendre      Espace : rejouer
    Scène 1 : duel interactif    2 : le défi 10x10    3 : la vallée du regret
    Scène 4 : la course          5 : le verdict
"""
import argparse
import csv
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button

from data.classics import CLASSICS, classic_normalized
from data.generator import generate_game
from eval.common import ROOT, best_variant, load_model, predict
from solvers.lemke_howson import lemke_howson
from solvers.regret import epsilon_nash_np, regret_np, regret_torch
from solvers.regret_opt import solve_regret
from solvers.support_enum import polish

NAVY, BLUE, ORANGE, GREEN, GREY = "#0f2a43", "#2b7bba", "#e8710a", "#1a9850", "#8a97a3"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlecolor": NAVY,
                     "keymap.pan": [], "keymap.back": [], "keymap.forward": []})
# couleurs du duel (fond clair, comme les autres scènes)
PANEL, GRID, SOFT, CYAN, RED, VIOLET = "#f1f4f8", "#c9d2dc", GREY, BLUE, "#d0021b", "#7b5cd6"
FG, MOVES = NAVY, ["Pierre", "Feuille", "Ciseaux"]


def descend(A, B, x0, y0, lr=0.3, max_iter=600, exact=True):
    """Adam sur softmax, un départ ; garde chaque étape (itération, x, y, eps)."""
    At, Bt = torch.tensor(A), torch.tensor(B)
    theta = torch.log(torch.tensor(x0) + 1e-6).requires_grad_(True)
    phi = torch.log(torch.tensor(y0) + 1e-6).requires_grad_(True)
    opt, steps = torch.optim.Adam([theta, phi], lr=lr), []
    for it in range(max_iter + 1):
        x, y = torch.softmax(theta, 0), torch.softmax(phi, 0)
        xn, yn = x.detach().numpy().copy(), y.detach().numpy().copy()
        steps.append((it, xn, yn, epsilon_nash_np(A, B, xn, yn)))
        if exact and it % 5 == 0:
            q = polish(A, B, xn, yn)
            if q is not None and epsilon_nash_np(A, B, *q) < 1e-6:
                steps.append((it, *q, epsilon_nash_np(A, B, *q)))
                break
        opt.zero_grad()
        regret_torch(At, Bt, x, y).backward()
        opt.step()
    return steps


class Duel:
    """État du duel + dessin. Une machine = stratégie mixte y sur (Pierre, Feuille, Ciseaux)."""

    def __init__(self, plt, fig, A_raw, machines, seed=0):
        self.plt, self.fig, self.A = plt, fig, A_raw
        # liste de (nom, couleur, y, eps_normalisé, description)
        self.machines = machines
        self.rng = np.random.default_rng(seed)
        self.mode = 0
        gs = fig.add_gridspec(1, 3, left=.04, right=.98, top=.84, bottom=.27,
                              width_ratios=[1, 1.35, .95], wspace=.18)
        self.ax_tri = fig.add_subplot(gs[0, 0])
        self.ax_sc = fig.add_subplot(gs[0, 1])
        self.ax_inf = fig.add_subplot(gs[0, 2])
        fig.text(.03, .945, "1 / 5", color=ORANGE, fontsize=13, weight="bold")
        self.sup = fig.text(.09, .94, "", color=NAVY,
                            fontsize=20, weight="bold")
        self.sub = fig.text(.09, .895, "", color=SOFT, fontsize=12)
        self.reset()

    @property
    def y(self):
        return self.machines[self.mode][2]

    def edge(self):
        """Avantage moyen par partie de la meilleure triche, et le coup correspondant."""
        Ay = self.A @ self.y
        return float(Ay.max()), int(Ay.argmax())

    def reset(self):
        self.n, self.score, self.exp = 0, 0.0, 0.0
        self.counts = np.zeros(3)
        self.hn, self.hs, self.he = [0], [0.0], [0.0]
        self.trail, self.last = [], None

    def set_mode(self, k):
        self.mode = k % len(self.machines)
        self.reset()

    def play(self, human, k=1):
        """Joue k parties ; `human` est un coup (int) ou une stratégie mixte (vecteur de 3)."""
        p = np.eye(3)[human] if np.isscalar(
            human) else np.asarray(human, float)
        i = self.rng.choice(3, size=k, p=p)
        j = self.rng.choice(3, size=k, p=self.y)
        cs = np.cumsum(self.A[i, j])
        step = max(1, k // 40)
        idx = np.unique(np.append(np.arange(step - 1, k, step), k - 1))
        per_round = float(p @ self.A @ self.y)
        for t in idx:
            self.hn.append(self.n + int(t) + 1)
            self.hs.append(self.score + float(cs[t]))
            self.he.append(self.exp + per_round * (int(t) + 1))
        self.n += k
        self.score += float(cs[-1])
        self.exp += per_round * k
        self.counts += np.bincount(i, minlength=3)
        self.trail = (self.trail + [self.counts / self.n])[-60:]
        self.last = (int(i[-1]), int(j[-1]), float(self.A[i[-1], j[-1]]))

    def cheat(self, k):
        self.play(self.edge()[1], k)

    def render(self, banner=None, sub=None):
        name, col, y, eps, desc = self.machines[self.mode]
        edge, best = self.edge()
        self.sup.set_text(banner or "Peux-tu battre l'équilibre de Nash ?")
        self.sub.set_text(sub if sub is not None else
                          "Pierre-feuille-ciseaux : tu joues contre la stratégie prédite par le BiCNN")
        V = np.array([[.5, .866], [0, 0], [1, 0]])

        ax = self.ax_tri
        ax.clear()
        ax.set_axis_off()
        ax.set_aspect("equal")
        ax.set_xlim(-.2, 1.2)
        ax.set_ylim(-.22, 1.05)
        ax.add_patch(self.plt.Polygon(V, fill=True, fc=PANEL, ec=GRID, lw=2))
        ax.plot(*(np.ones(3) / 3 @ V), "+",
                color=GREEN, ms=18, mew=3, zorder=3)
        ax.text(.5, .22, "équilibre\nexact", color=GREEN,
                ha="center", va="top", fontsize=9)
        for k, nm in enumerate(MOVES):
            ax.text(*(V[k] + (V[k] - V.mean(0)) * .24), nm, ha="center", va="center", fontweight="bold",
                    color=ORANGE if (k == best and edge > 1e-6) else FG)
        if self.trail:
            pts = np.array(self.trail) @ V
            ax.plot(pts[:, 0], pts[:, 1], "-", color=CYAN,
                    alpha=.5, lw=1.5, zorder=4)
            ax.plot(*pts[-1], "o", color=CYAN, ms=11, zorder=5, mec="white")
        ax.plot(*(y @ V), "o", color=ORANGE, ms=17,
                zorder=6, mec="white", mew=2)
        ax.set_title("Où se placent les stratégies", fontsize=11)
        ax.text(.5, -.16, "orange : la machine     bleu : fréquence de TES coups", ha="center",
                color=SOFT, fontsize=8.5)

        ax = self.ax_sc
        ax.clear()
        ax.axhline(0, color=GRID, lw=1.2)
        if self.n:
            ax.plot(self.hn, self.he, "--", color=VIOLET,
                    lw=2, label="score espéré (théorie)")
            ax.plot(self.hn, self.hs, color=CYAN,
                    lw=2.2, label="ton score réel")
            ax.set_xlim(0, max(self.n * 1.05, 10))
            ax.legend(loc="upper left", fontsize=9)
        else:
            ax.set_xlim(0, 10)
            ax.set_ylim(-1, 1)
        ax.set_title("Ton score cumulé (victoire +1, défaite −1)", fontsize=11)
        ax.set_xlabel("parties jouées")
        ax.grid(alpha=.15)

        ax = self.ax_inf
        ax.clear()
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.text(0, .98, "Machine", color=SOFT, fontsize=9, va="top")
        ax.text(0, .93, name, color=col, fontsize=15,
                fontweight="bold", va="top")
        ax.text(0, .86, desc, color=SOFT, fontsize=8.5, va="top")
        ax.text(0, .74, "ε du réseau (normalisé)",
                color=SOFT, fontsize=9, va="top")
        ax.text(0, .69, f"{eps:.1e}" if eps > 1e-12 else "≈ 0", fontsize=19, fontweight="bold",
                color=GREEN if eps < 1e-6 else ORANGE, va="top")
        ax.text(0, .55, "Gain d'un tricheur / partie",
                color=SOFT, fontsize=9, va="top")
        ax.text(0, .50, f"{edge:+.3f}" if edge > 1e-6 else "0", fontsize=19, fontweight="bold",
                color=GREEN if edge < 1e-6 else RED, va="top")
        if edge < 1e-6:
            v, vc = "Inattaquable : aucune triche\nne rapporte, jamais.", GREEN
        else:
            v, vc = f"Exploitable : jouer {MOVES[best]}\nbat cette machine en moyenne.", RED
        ax.text(0, .35, v, color=vc, fontsize=10.5,
                fontweight="bold", va="top")
        ax.text(
            0, .20, f"Parties : {self.n}    Score : {self.score:+.0f}", fontsize=11, va="top")
        if self.last:
            i, j, g = self.last
            ax.text(0, .13, f"Dernier coup : {MOVES[i]} contre {MOVES[j]} → "
                    f"{'gagné' if g > 0 else 'perdu' if g < 0 else 'nul'}",
                    fontsize=9.5, color=CYAN, va="top")
        ax.text(0, .04, "ε = avantage moyen d'un tricheur",
                fontsize=9, color=VIOLET, style="italic", va="top")


def build_machines(net, variant):
    A, B, _ = classic_normalized("pierre_feuille_ciseaux")
    X, Y = predict(net, A[None], B[None])
    x, y = X[0], Y[0]
    xr, yr, _ = solve_regret(
        A, B, x0=x, y0=y, n_restarts=1, max_iter=1000, check_every=5)
    if epsilon_nash_np(A, B, xr, yr) >= 1e-6:
        xr, yr, _ = solve_regret(A, B, x0=x, y0=y, check_every=5)
    naive = np.array([.6, .2, .2])
    return [
        ("BiCNN brut", CYAN, y, epsilon_nash_np(A, B, x, y),
         f"prédiction du réseau ({variant}), ~1 ms"),
        ("BiCNN + optimiseur", GREEN, yr, epsilon_nash_np(A,
         B, xr, yr), "même prédiction, réparée (exacte)"),
        ("Machine naïve", RED, naive, epsilon_nash_np(
            A, B, np.ones(3) / 3, naive), "joue 60 % Pierre"),
    ]


def compute(seed):
    """Tous les calculs sont faits une fois, avant l'affichage."""
    torch.set_num_threads(1)
    A, B = generate_game(10, 10, "normal", np.random.default_rng(seed))
    net = load_model(best_variant())
    predict(net, A[None], B[None])
    t = time.perf_counter()
    X, Y = predict(net, A[None], B[None])
    t_net = 1e3 * (time.perf_counter() - t)
    rng = np.random.default_rng(0)
    cold = descend(A, B, rng.dirichlet(np.ones(10)),
                   rng.dirichlet(np.ones(10)))
    warm = descend(A, B, X[0], Y[0])
    t = time.perf_counter()
    lh = lemke_howson(A, B)
    t_lh = 1e3 * (time.perf_counter() - t)
    R, S, _ = classic_normalized("pierre_feuille_ciseaux")
    start = np.array([0.85, 0.10, 0.05])
    rps = descend(R, S, start, start, lr=0.05, max_iter=150, exact=False)

    variant = best_variant()
    machines = build_machines(net, variant)
    lines = [f"Modèle BiCNN : {variant}", "", "Duel pierre-feuille-ciseaux"]
    for name, _, y, eps, _ in machines:
        lines.append(f"  {name:<22} y = {np.round(y, 3)}   eps = {eps:.2e}")
    lines += ["", f"Jeu 10x10 (graine {seed})", f"  {'méthode':<22}{'eps-Nash':>12}{'temps / itérations':>22}",
              f"  {'BiCNN seul':<22}{epsilon_nash_np(A, B, X[0], Y[0]):>12.2e}{t_net:>19.2f} ms"]
    if lh is not None:
        lines.append(
            f"  {'Lemke-Howson':<22}{epsilon_nash_np(A, B, *lh):>12.2e}{t_lh:>19.2f} ms")
    for name, run in (("optimiseur (hasard)", cold), ("optimiseur (BiCNN)", warm)):
        lines.append(f"  {name:<22}{run[-1][3]:>12.2e}{run[-1][0]:>19d} it")
    T = read_benchmark()
    lines += ["", "Benchmark (jeux 7x7 à 10x10, un seul départ)"]
    for name, key in (("départ au hasard", "aleatoire"), ("départ BiCNN", "warm start")):
        r = T[f"optimiseur 1 depart {key}", "hors taille 7-10"]
        lines.append(f"  {name:<22}succès {100 * float(r['succes_1e6']):.1f} %   "
                     f"temps médian {float(r['temps_ms']):.0f} ms")
    print("\n".join(lines))
    out = os.path.join(ROOT, "results", "demo")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "resultats.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return dict(A=A, B=B, X=X[0], Y=Y[0], cold=cold, warm=warm, rps=rps, R=R, S=S,
                machines=machines, seed=seed)


def read_benchmark():
    with open(os.path.join(ROOT, "results", "benchmark.csv"), encoding="utf-8") as f:
        return {(r["methode"], r["taille"]): r for r in csv.DictReader(f)}


def header(fig, step, title, explain, keep):
    fig.text(.03, .945, f"{step} / 5", color=ORANGE,
             fontsize=13, weight="bold")
    fig.text(.09, .94, title, color=NAVY, fontsize=20, weight="bold")
    fig.text(.09, .895, explain, color=GREY, fontsize=12)
    fig.text(.5, .085, "À retenir : " + keep, ha="center", color="white", fontsize=12.5,
             bbox=dict(boxstyle="round,pad=.6", fc=NAVY, ec="none"))


def scene_challenge(fig, d):
    header(fig, 2, "Le défi : que doit jouer chacun ?",
           "Deux joueurs, 10 stratégies chacun. Orange : intuition du réseau. Vert : équilibre exact.",
           "le réseau devine en une fraction de milliseconde, mais il approche seulement.")
    x, y = d["warm"][-1][1], d["warm"][-1][2]
    boxes = []
    for k, (M, name) in enumerate(((d["A"], "Gains du joueur 1 (A)"), (d["B"], "Gains du joueur 2 (B)"))):
        ax = fig.add_axes([.06 + .24 * k, .25, .2, .52])
        ax.imshow(M, cmap="RdBu_r", vmin=-2.5, vmax=2.5)
        ax.set(title=name, xticks=range(10), yticks=range(10), xticklabels=range(1, 11),
               yticklabels=range(1, 11))
        ax.tick_params(labelsize=7, length=0)
        for i in np.flatnonzero(x > 1e-6):
            for j in np.flatnonzero(y > 1e-6):
                boxes.append(ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                                    ec=GREEN, lw=3, visible=False)))
    groups = []
    for k, (guess, true, who) in enumerate(((d["X"], x, "Joueur 1"), (d["Y"], y, "Joueur 2"))):
        ax = fig.add_axes([.58, .53 - .33 * k, .39, .24])
        i = np.arange(1, 11)
        g = ax.bar(i - .2, 0 * guess, .4, color=ORANGE, label="BiCNN")
        e = ax.bar(i + .2, 0 * true, .4, color=GREEN, label="exact")
        ax.set(title=f"{who} : probabilités", ylim=(0, 1.05), xticks=i)
        ax.legend(frameon=False, fontsize=9)
        groups.append((g, guess, e, true))

    def update(n):
        a, b = min(1, n / 30), min(1, max(0, n - 45) / 30)
        for g, guess, e, true in groups:
            for bar, v in zip(g, guess):
                bar.set_height(a * v)
            for bar, v in zip(e, true):
                bar.set_height(b * v)
        for box in boxes:
            box.set_visible(n > 45)
    return update, 76


def scene_valley(fig, d):
    header(fig, 3, "La vallée du regret (pierre-feuille-ciseaux)",
           "La hauteur est le regret : ce qu'on peut gagner contre cette façon de jouer.",
           "trouver l'équilibre revient à descendre au point le plus bas (regret = 0).")
    V = np.array([[0, 0], [1, 0], [.5, .866]])
    k = 45
    P = np.array([(i, j, k - i - j) for i in range(k + 1)
                 for j in range(k + 1 - i)]) / k
    h = np.sqrt([regret_np(d["R"], d["S"], p, p) for p in P])
    path = np.array([s[1] for s in d["rps"]])
    xy = path @ V
    hp = np.sqrt([regret_np(d["R"], d["S"], p, p) for p in path]) + .04
    ax = fig.add_axes([.02, .13, .66, .76], projection="3d",
                      computed_zorder=False)
    ax.plot_trisurf(*(P @ V).T, h, cmap="viridis", alpha=.85, linewidth=0)
    for corner, name in zip(V, ("Pierre", "Feuille", "Ciseaux")):
        ax.text(*corner, 2.0, name, ha="center", weight="bold", color=NAVY)
    ax.set_axis_off()
    line, = ax.plot([], [], [], color="#d0021b", lw=3, zorder=10)
    ball, = ax.plot([], [], [], "o", ms=13,
                    color="#d0021b", mec="white", zorder=11)
    bars = fig.add_axes([.72, .3, .24, .42])
    rects = bars.bar(["Pierre", "Feuille", "Ciseaux"],
                     path[0], color=[BLUE, ORANGE, GREEN])
    bars.axhline(1 / 3, ls="--", color=GREY)
    bars.set_ylim(0, 1)

    def update(n):
        i = min(len(path) - 1, n)
        line.set_data_3d(*xy[:i + 1].T, hp[:i + 1])
        ball.set_data_3d(*xy[i:i + 1].T, hp[i:i + 1])
        for r, v in zip(rects, path[i]):
            r.set_height(v)
        bars.set_title(
            f"Itération {d['rps'][i][0]}   ε = {d['rps'][i][3]:.4f}")
        ax.view_init(45, -95 + .1 * n)
    return update, len(path) + 30


def scene_race(fig, d):
    header(fig, 4, "La course : au hasard contre BiCNN",
           "Même jeu 10×10, même algorithme. Seul le point de départ change.",
           "les deux parties du projet s'entraident : le réseau devine, l'optimiseur termine.")
    runs = [("Départ au hasard", BLUE, d["cold"]),
            ("Départ prédit par le BiCNN", ORANGE, d["warm"])]
    last = max(r[2][-1][0] for r in runs)
    curve = fig.add_axes([.55, .24, .42, .54])
    curve.set(xlim=(0, last + 5), ylim=(1e-9, 5), yscale="log", xlabel="itération",
              title="Distance à l'équilibre (ε)")
    curve.axhline(1e-6, color=GREEN, ls="--")
    parts = []
    for k, (name, color, steps) in enumerate(runs):
        rects = []
        for p in range(2):
            ax = fig.add_axes([.05 + .23 * p, .53 - .31 * k, .2, .22])
            rects.append(ax.bar(range(1, 11), steps[0][p + 1], color=color))
            ax.set(ylim=(0, 1.05), xticks=range(1, 11))
            ax.tick_params(labelsize=7)
        label = fig.text(.05, .79 - .31 * k, "", color=color,
                         weight="bold", fontsize=13)
        line, = curve.plot([], [], color=color, lw=2.5, label=name)
        dot, = curve.plot([], [], "o", color=color, ms=10)
        parts.append((name, steps, rects, label, line, dot))
    curve.legend(frameon=False)
    stride = max(1, last // 100)

    def update(n):
        it = min(last, n * stride)
        for name, steps, rects, label, line, dot in parts:
            seen = [s for s in steps if s[0] <= it]
            for p in range(2):
                for r, v in zip(rects[p], seen[-1][p + 1]):
                    r.set_height(v)
            eps = seen[-1][3]
            label.set_text(f"{name} : " + (f"ARRIVÉ à l'itération {seen[-1][0]}" if eps < 1e-6
                                           else f"ε = {eps:.3f}"))
            vals = [max(s[3], 2e-9) for s in seen]
            line.set_data([s[0] for s in seen], vals)
            dot.set_data([seen[-1][0]], vals[-1:])
    return update, last // stride + 25


def scene_results(fig, d):
    header(fig, 5, "Le verdict sur des centaines de jeux",
           "Résultats du benchmark (results/benchmark.csv).",
           "le regret dans la perte et le départ par BiCNN apportent un gain net ; limite : pas 100 %.")
    T = read_benchmark()
    sizes = ["2-6", "7x7", "8x8", "9x9", "10x10"]
    ax = fig.add_axes([.06, .24, .42, .55])
    for m, name, c in (("uniforme", "uniforme", GREY), ("BiCNN gains", "perte sur les gains", BLUE),
                       ("BiCNN combined", "gains + regret", GREEN), ("BiCNN regret", "regret seul", ORANGE)):
        ax.semilogy(sizes, [float(T[m, s]["eps_median"])
                    for s in sizes], "-o", color=c, lw=2.5, label=name)
    ax.set(title="ε médian du réseau (plus bas = mieux)",
           xlabel="taille du jeu (7 et plus : jamais vue)")
    ax.legend(frameon=False)
    opts = ["optimiseur 1 depart aleatoire", "optimiseur 1 depart warm start"]
    charts = []
    for k, (key, scale, title, fmt) in enumerate((("succes_1e6", 100, "Succès, 1 départ (7×7 à 10×10)", "{:.0f} %"),
                                                  ("temps_ms", 1, "Temps médian par jeu", "{:.0f} ms"))):
        b = fig.add_axes([.56 + .22 * k, .24, .18, .55])
        v = [scale * float(T[o, "hors taille 7-10"][key]) + 1e-9 for o in opts]
        rects = b.bar(["hasard", "BiCNN"], [0, 0], color=[BLUE, ORANGE])
        b.set(title=title, ylim=(0, max(v) * 1.18), yticks=[])
        b.spines["left"].set_visible(False)
        b.title.set_fontsize(10)
        texts = [b.text(i, 0, "", ha="center", va="bottom",
                        weight="bold") for i in range(2)]
        charts.append((rects, texts, v, fmt))

    def update(n):
        a = min(1, n / 35)
        for rects, texts, values, fmt in charts:
            for r, t, v in zip(rects, texts, values):
                r.set_height(a * v)
                t.set_y(a * v)
                t.set_text(fmt.format(a * v))
    return update, 36


def scene_duel(fig, d):
    """Scène 1 : le duel interactif à pierre-feuille-ciseaux."""
    duel = Duel(
        plt, fig, CLASSICS["pierre_feuille_ciseaux"]["A"], d["machines"], d["seed"])

    def act(fn):
        def cb(_):
            fn()
            duel.render()
            fig.canvas.draw_idle()
        return cb

    specs = [("Pierre", lambda: duel.play(0), "#dbe7f3"), ("Feuille", lambda: duel.play(1), "#dbe7f3"),
             ("Ciseaux", lambda: duel.play(2), "#dbe7f3"),
             ("Hasard ×2000", lambda: duel.play(np.ones(3) / 3, 2000), "#e8e2f7"),
             ("Triche ×200", lambda: duel.cheat(200), "#fbe0e0"),
             ("Triche ×20 000", lambda: duel.cheat(20000), "#f6c9c9"),
             ("Machine suivante ▸", lambda: duel.set_mode(duel.mode + 1), "#d6f0dd"),
             ("Reset", duel.reset, "#e3e7ec")]
    fig._buttons = []
    for k, (label, fn, color) in enumerate(specs):
        b = Button(fig.add_axes([.04 + k * .117, .095, .108, .065]), label,
                   color=color, hovercolor="#ffe3c2")
        b.label.set_fontsize(10)
        b.label.set_fontweight("bold")
        b.on_clicked(act(fn))
        fig._buttons.append(b)
    if d.get("export"):            # image de secours : montrer un duel déjà joué
        duel.cheat(20000)
    duel.render()
    return (lambda n: None), 0


SCENES = [scene_duel, scene_challenge, scene_valley, scene_race, scene_results]


def show(data):
    fig = plt.figure(figsize=(13.33, 7.5), facecolor="white")
    state = dict(k=0, n=0, update=None, length=0,
                 buttons=[], paused=False, pause=None)

    def load(k):
        fig.clf()
        state.update(k=k % len(SCENES), n=0, paused=False, pause=None)
        state["update"], state["length"] = SCENES[state["k"]](fig, data)
        state["buttons"] = []
        for pos, text, step in ((.02, "< Précédent", -1), (.89, "Suivant >", 1)):
            b = Button(fig.add_axes([pos, .012, .09, .042]), text)
            b.on_clicked(lambda _, s=step: load(state["k"] + s))
            state["buttons"].append(b)
        # pas de pause pour le duel (rien n'est animé)
        if state["length"]:
            state["pause"] = Button(fig.add_axes([.445, .012, .11, .042]), "Pause (P)",
                                    color="#ffe3c2", hovercolor="#ffd19a")
            state["pause"].on_clicked(lambda _: toggle_pause())
        fig.canvas.draw_idle()

    def toggle_pause():
        if state["pause"] is None:
            return
        state["paused"] = not state["paused"]
        state["pause"].label.set_text(
            "Reprendre (P)" if state["paused"] else "Pause (P)")
        fig.canvas.draw_idle()

    def tick():
        if not state["paused"] and state["n"] <= state["length"]:
            state["update"](state["n"])
            state["n"] += 1
            fig.canvas.draw_idle()

    def key(e):
        if e.key in ("p", "P"):
            toggle_pause()
        elif e.key in ("right", "left", " "):
            load(state["k"] + {"right": 1, "left": -1, " ": 0}[e.key])

    fig.canvas.mpl_connect("key_press_event", key)
    load(0)
    timer = fig.canvas.new_timer(interval=50)
    timer.add_callback(tick)
    timer.start()
    plt.show()


def export(data):
    out = os.path.join(ROOT, "results", "demo")
    os.makedirs(out, exist_ok=True)
    with PdfPages(os.path.join(out, "demo.pdf")) as pdf:
        for k, scene in enumerate(SCENES, 1):
            fig = plt.figure(figsize=(13.33, 7.5), facecolor="white")
            update, length = scene(fig, data)
            for n in (length,):
                update(n)
            fig.savefig(os.path.join(out, f"scene{k}.png"), dpi=130)
            pdf.savefig(fig)
            plt.close(fig)
    print("\nimages et PDF dans", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=1, help="jeu 10x10")
    ap.add_argument("--export", action="store_true")
    a = ap.parse_args()
    if a.export:
        plt.switch_backend("Agg")
    data = compute(a.seed)
    data["export"] = a.export
    (export if a.export else show)(data)
