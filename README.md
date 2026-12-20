# Prédiction de l'équilibre de Nash en stratégies mixtes (TP théorie des jeux)

Optimisation du regret (Partie I) et réseau convolutif BiCNN (Partie II) pour calculer un équilibre
de Nash de jeux à deux joueurs. **Toutes les commandes se lancent depuis la racine `nash/`.**

## Démarrage rapide

```
pip install -r requirements.txt
python -m pytest tests -q          # tous les tests doivent être verts
python demo.py                     # démonstration animée (flèches : changer de scène)
python demo.py --export            # copie de secours : images, PDF et texte dans results/demo/
```

## Organisation du dépôt

| Dossier | Contenu |
|:--|:--|
| `data/` | générateur de jeux, jeux classiques, jeux de données `.npz` (`data/files/`) |
| `solvers/` | `regret.py`, `support_enum.py` (énumération des supports), `regret_opt.py` (optimiseur), `lemke_howson.py` |
| `models/` | `bicnn.py`, `losses.py`, `augment.py`, `checkpoints/` (modèles entraînés) |
| `eval/` | `benchmark.py`, `figures.py`, `metrics.py`, `common.py`, `part1_experiments.py`, `part1_validation.py`, `lh_runner.py` |
| `export_p2_p4/` | jeux hors taille et prédictions du réseau, lus par `eval/common.py` et par le warm start (à ne pas supprimer) |
| `notebooks/` | notebook d'entraînement du BiCNN (Colab) |
| `tests/` | tests automatiques (`pytest`) |
| `results/` | tableaux (CSV, `tableaux.md`) et figures ; `part1/` : résultats de la Partie I ; `p3/` : sorties du notebook |

## Reproduire les résultats

```
python -m eval.part1_experiments validate        # results/part1 : tableau T1 (optimiseur contre énumération)
python -m eval.part1_experiments curves 100 3000 # figure F1 (courbes de convergence du regret)
python -m eval.part1_validation all              # validation en 4 niveaux (ou 1, 2, 3, 4 séparément)
python -m eval.part1_experiments warmstart export_p2_p4 regret    # table_T3_regret.csv
python -m eval.part1_experiments warmstart export_p2_p4 combined  # table_T3_combined.csv
python -m eval.benchmark                         # results/benchmark.csv (15 à 30 min sur CPU)
python -m eval.benchmark --quick                 # essai en moins d'une minute
python -m eval.figures                           # tableaux T1 à T4 et figures F1 à F3
```

Après avoir produit les fichiers `table_*.csv` de la Partie I, les ranger dans `results/part1/` avant de lancer `eval.figures`.
Les résultats sont déjà fournis dans `results/` : on ne relance le benchmark que si les modèles ou les solveurs changent.

## Fonctions principales

- `solvers/regret.py` : `regret`, `epsilon_nash`, `normalize` (versions numpy et torch).
- `solvers/regret_opt.py` : `solve_regret(A, B, x0=None, y0=None, n_restarts=30)` renvoie `(x, y, info)` ;
  Adam sur softmax, redémarrages en parallèle, résolution exacte du support, arrêt anticipé.
- `solvers/support_enum.py` : `support_enumeration(A, B)` (exacte jusqu'en 8×8) et `polish`.
- `solvers/lemke_howson.py` : `lemke_howson(A, B)` renvoie `(x, y)` ou `None`.

## Tests

| Fichier | Contenu |
|:--|:--|
| `test_part1.py` | regret, pivot de Gauss, énumération, optimiseur, résolution exacte du support |
| `test_lh.py`, `test_lh_bug.py` | Lemke–Howson sur jeux aléatoires ; jeu 6×6 qui faisait boucler `nashpy` |
| `test_dataset.py`, `test_dataset_full.py` | jeux classiques ; tous les fichiers de `data/files/` |
| `test_p4_models.py`, `test_p4_data.py`, `test_p4_compare.py` | formes du BiCNN, données du benchmark, cohérence des méthodes |

## Lire les résultats

- `n_jeux` de chaque ligne de `results/benchmark.csv` donne le nombre de jeux évalués ; il varie selon la méthode.
- Les temps (`temps_ms`) d'un même fichier viennent de la même exécution et de la même machine ;
  ils varient d'une exécution à l'autre selon la charge : seuls les ordres de grandeur sont fiables.
- `err_gain` mesure l'écart au gain de l'équilibre de Lemke–Howson : elle peut être non nulle avec un
  équilibre exact, car un jeu a parfois plusieurs équilibres. La mesure de référence est `eps_median`.
