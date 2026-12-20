# Tableaux P4

## T1 - validation de la Partie I

| taille | opt_succes | opt_ms | enum_succes | enum_ms | opt_proche_d_un_eq_enum |
|---|---|---|---|---|---|
| 2x2 | 1 | 98.231 | 1 | 0.582 | 1 |
| 3x3 | 1 | 96.686 | 1 | 2.075 | 1 |
| 4x4 | 1 | 96.891 | 1 | 8.067 | 1 |
| 5x5 | 0.96 | 115.612 | 1 | 34.746 | 0.96 |
| 6x6 | 0.96 | 268.213 | 1 | 391.244 | 0.96 |
| 7x7 | 0.94 | 259.589 | 1 | 1680.982 | 0.94 |
| 8x8 | 0.94 | 249.249 | 1 | 6818.441 | 0.94 |

## T2 - comparaison des méthodes

| methode | taille | n_jeux | eps_median | eps_p90 | succes_1e6 | succes_1e2 | succes_5e2 | err_gain | temps_ms |
|---|---|---|---|---|---|---|---|---|---|
| aleatoire | 2-6 | 2000 | 0.912 | 1.532 | 0 | 5.0e-04 | 0.001 | 0.947 | 0 |
| uniforme | 2-6 | 2000 | 0.73 | 1.112 | 0 | 0 | 0 | 0.916 | 0 |
| BiCNN gains | 2-6 | 2000 | 0.07 | 0.35 | 0 | 0.152 | 0.431 | 0.254 | 0.177 |
| BiCNN regret | 2-6 | 2000 | 0.004 | 0.2 | 0.263 | 0.534 | 0.653 | 0.248 | 0.141 |
| BiCNN combined | 2-6 | 2000 | 0.017 | 0.216 | 0.026 | 0.451 | 0.636 | 0.231 | 0.146 |
| Lemke-Howson | 2-6 | 2000 | 0 | 1.1e-16 | 1 | 1 | 1 | 5.7e-09 | 0.425 |
| optimiseur 30 departs | 2-6 | 200 | 0 | 1.1e-16 | 0.995 | 0.995 | 1 | 0.193 | 216.247 |
| optimiseur 1 depart aleatoire | 2-6 | 200 | 2.8e-17 | 0.095 | 0.74 | 0.76 | 0.85 | 0.398 | 183.189 |
| optimiseur 1 depart warm start | 2-6 | 200 | 0 | 2.2e-16 | 0.915 | 0.925 | 0.98 | 0.204 | 24.398 |
| enumeration | 2-6 | 200 | 0 | 5.6e-17 | 1 | 1 | 1 | 0.109 | 10.105 |
| BiCNN + 30 départs | hors taille 7-10 | 200 | 0 | 2.0e-16 | 0.985 | 0.995 | 1 | 0.352 | 78.603 |
| BiCNN combined | hors taille 7-10 | 800 | 0.251 | 0.637 | 0.004 | 0.113 | 0.204 | 0.456 | 0.54 |
| BiCNN gains | hors taille 7-10 | 800 | 0.36 | 0.824 | 0 | 0.007 | 0.069 | 0.475 | 0.683 |
| BiCNN regret | hors taille 7-10 | 800 | 0.167 | 0.564 | 0.124 | 0.292 | 0.357 | 0.482 | 0.568 |
| Lemke-Howson | hors taille 7-10 | 800 | 0 | 3.3e-16 | 1 | 1 | 1 | 1.6e-08 | 1.034 |
| aleatoire | hors taille 7-10 | 800 | 0.785 | 1.145 | 0 | 0 | 0 | 1.031 | 0 |
| optimiseur 1 depart aleatoire | hors taille 7-10 | 200 | 0.013 | 0.058 | 0.39 | 0.46 | 0.87 | 0.573 | 5914.955 |
| optimiseur 1 depart warm start | hors taille 7-10 | 200 | 0 | 0.04 | 0.69 | 0.755 | 0.915 | 0.39 | 98.055 |
| optimiseur 30 departs | hors taille 7-10 | 200 | 2.8e-17 | 2.2e-16 | 0.98 | 0.99 | 1 | 0.43 | 226.364 |
| uniforme | hors taille 7-10 | 800 | 0.572 | 0.798 | 0 | 0 | 0 | 1.026 | 0 |
| BiCNN + 30 départs | rectangles | 100 | 0 | 2.2e-16 | 0.99 | 0.99 | 1 | 0.322 | 78.447 |
| BiCNN combined | rectangles | 400 | 0.24 | 0.63 | 0 | 0.113 | 0.203 | 0.428 | 0.427 |
| BiCNN gains | rectangles | 400 | 0.32 | 0.71 | 0 | 0.018 | 0.087 | 0.455 | 0.457 |
| BiCNN regret | rectangles | 400 | 0.163 | 0.53 | 0.125 | 0.285 | 0.355 | 0.428 | 0.553 |
| Lemke-Howson | rectangles | 400 | 0 | 2.2e-16 | 1 | 1 | 1 | 1.3e-08 | 1.122 |
| aleatoire | rectangles | 400 | 0.809 | 1.213 | 0 | 0 | 0 | 1.041 | 0 |
| optimiseur 1 depart aleatoire | rectangles | 100 | 0.003 | 0.05 | 0.49 | 0.55 | 0.9 | 0.571 | 6033.759 |
| optimiseur 1 depart warm start | rectangles | 100 | 1.1e-16 | 0.039 | 0.68 | 0.74 | 0.92 | 0.342 | 144.258 |
| optimiseur 30 departs | rectangles | 100 | 4.3e-17 | 2.2e-16 | 0.98 | 0.98 | 1 | 0.398 | 253.293 |
| uniforme | rectangles | 400 | 0.605 | 0.874 | 0 | 0 | 0 | 1.036 | 0 |

## T3 - warm start (itérations, 1 départ, 50 jeux)

| taille | variante | n_jeux | eps_prediction_median | froid_succes | froid_iters_mediane | chaud_succes | chaud_iters_mediane | chaud_plus_rapide |
|---|---|---|---|---|---|---|---|---|
| 6x9 | combined | 50 | 0.295 | 0.38 | 80 | 0.68 | 20 | 0.917 |
| 7x7 | combined | 50 | 0.173 | 0.4 | 95 | 0.82 | 10 | 0.778 |
| 8x8 | combined | 50 | 0.244 | 0.3 | 240 | 0.62 | 30 | 0.8 |
| 8x10 | combined | 50 | 0.327 | 0.4 | 85 | 0.48 | 30 | 0.7 |
| 9x9 | combined | 50 | 0.343 | 0.22 | 220 | 0.62 | 20 | 1 |
| 10x10 | combined | 50 | 0.411 | 0.3 | 220 | 0.46 | 30 | 1 |
| 6x9 | regret | 50 | 0.187 | 0.38 | 80 | 0.7 | 20 | 0.929 |
| 7x7 | regret | 50 | 0.109 | 0.4 | 95 | 0.74 | 10 | 0.824 |
| 8x8 | regret | 50 | 0.124 | 0.3 | 240 | 0.64 | 10 | 0.889 |
| 8x10 | regret | 50 | 0.161 | 0.4 | 85 | 0.5 | 10 | 0.7 |
| 9x9 | regret | 50 | 0.224 | 0.22 | 220 | 0.66 | 10 | 1 |
| 10x10 | regret | 50 | 0.249 | 0.3 | 220 | 0.56 | 20 | 1 |

## T4 - ablation de la perte (combinée : lambda = 3)

| taille | perte | eps_median | succes_5e2 | err_gain |
|---|---|---|---|---|
| 2-6 | gains seuls (thèse) | 0.07 | 0.431 | 0.254 |
| 2-6 | regret seul | 0.004 | 0.653 | 0.248 |
| 2-6 | combinée | 0.017 | 0.636 | 0.231 |
| hors taille 7-10 | combinée | 0.251 | 0.204 | 0.456 |
| hors taille 7-10 | gains seuls (thèse) | 0.36 | 0.069 | 0.475 |
| hors taille 7-10 | regret seul | 0.167 | 0.357 | 0.482 |
| rectangles | combinée | 0.24 | 0.203 | 0.428 |
| rectangles | gains seuls (thèse) | 0.32 | 0.087 | 0.455 |
| rectangles | regret seul | 0.163 | 0.355 | 0.428 |
