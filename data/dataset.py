"""Construction des datasets (P1). Graine globale 42. Un .npz par taille,
clés A, B, x, y, u1, u2 (float32)."""
import os
import numpy as np
from .generator import generate_game
from solvers.lemke_howson import lemke_howson

SEED = 42


def make_games(m, n, dist, count, rng):
    """Génère `count` jeux résolus (A, B, x, y, u1, u2) ; écarte les échecs LH."""
    out = []
    while len(out) < count:
        A, B = generate_game(m, n, dist, rng)
        sol = lemke_howson(A, B)
        if sol is None:
            continue
        x, y = sol
        out.append((A, B, x, y, x @ A @ y, x @ B @ y))
    return out


def save_npz(path, games):
    A, B, x, y, u1, u2 = zip(*games)
    np.savez(path, A=np.stack(A).astype(np.float32), B=np.stack(B).astype(np.float32),
             x=np.stack(x).astype(np.float32), y=np.stack(y).astype(np.float32),
             u1=np.array(u1, np.float32), u2=np.array(u2, np.float32))


def build_mini(out_dir="data/files", per_combo=50):
    """Mini-dataset d'amorçage : 2x2 et 3x3, 50 jeux par loi => 200 jeux."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)
    for s in (2, 3):
        games = []
        for dist in ("uniform", "normal"):
            games += make_games(s, s, dist, per_combo, rng)
        save_npz(os.path.join(out_dir, f"mini_{s}x{s}.npz"), games)
        print(f"mini_{s}x{s}.npz : {len(games)} jeux")


if __name__ == "__main__":
    build_mini()
