"""P4 : chargement des modèles et des jeux de test (lit les fichiers de P3 sans les modifier)."""
import os
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXPORT = os.path.join(ROOT, "export_p2_p4")
MODELS = os.path.join(ROOT, "models", "checkpoints")
DATA = os.path.join(ROOT, "data", "files")
OUT = os.path.join(ROOT, "results")
VARIANTS = ("gains", "regret", "combined")
OOD_SQUARES = ((7, 7), (8, 8), (9, 9), (10, 10))
OOD_RECTS = ((6, 9), (8, 10))

from models.bicnn import BiCNN      # réseau de P3


def load_checkpoint(variant):
    return torch.load(os.path.join(MODELS, f"bicnn_{variant}.pt"),
                      map_location="cpu", weights_only=True)


def load_model(variant):
    net = BiCNN()
    net.load_state_dict(load_checkpoint(variant)["state"])
    return net.eval()


def best_variant():
    """Variante au plus petit eps médian de validation (critère de sélection du plan)."""
    return min(VARIANTS, key=lambda v: min(load_checkpoint(v)["hist"]["val_eps"]))


@torch.no_grad()
def predict(net, A, B):
    """A, B : (b, m, n) normalisées -> x (b, m), y (b, n) en float64."""
    x, y = net(torch.from_numpy(np.stack([A, B], 1).astype(np.float32)))
    x, y = x.double().numpy(), y.double().numpy()
    return x / x.sum(1, keepdims=True), y / y.sum(1, keepdims=True)


def load_test(m, n):
    d = np.load(os.path.join(EXPORT, f"test_{m}x{n}.npz"))
    return {k: d[k].astype(np.float64) for k in d.files}


def load_split_test(m, n):
    """Les 10 % de test de P3 (même découpage que son notebook, graine 42) ; None si absent."""
    path = os.path.join(DATA, f"train_{m}x{n}_800.npz")
    if not os.path.exists(path):
        return None
    d = np.load(path)
    idx = np.random.default_rng([42, m, n]).permutation(len(d["A"]))[int(.9 * len(d["A"])):]
    return {k: d[k][idx].astype(np.float64) for k in d.files}
