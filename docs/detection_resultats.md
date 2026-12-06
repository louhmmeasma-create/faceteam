## Banc d'essai du détecteur (YuNet)

Réglage actuel : `DETECTION_SCORE = 0.85`, `MIN_FACE_SIZE = 40`.

Cellule = % de photos où le visage est détecté ; (+x %) = photos avec un visage en trop (faux visage probable) ; dossiers « groupe » = nombre moyen de visages.

### Vue d'ensemble (meilleur visage de chaque photo)

| Situation | Photos | Confiance min | Confiance moy. | Taille min (px) | Taille moy. (px) |
|---|---|---|---|---|---|
| angle | 10 | 0.93 | 0.94 | 126 | 143 |
| faible_lumiere | 10 | 0.94 | 0.94 | 152 | 158 |
| loin | 10 | 0.92 | 0.93 | 51 | 72 |
| lunettes | 10 | 0.93 | 0.94 | 144 | 150 |
| normal | 10 | 0.95 | 0.95 | 151 | 154 |

### Effet de DETECTION_SCORE (MIN_FACE_SIZE = 40)

| Situation | score 0.5 | score 0.6 | score 0.7 | score 0.8 | score 0.85 * | score 0.9 | score 0.95 |
|---|---|---|---|---|---|---|---|
| angle | 100% | 100% | 100% | 100% | 100% | 100% | 0% |
| faible_lumiere | 100% | 100% | 100% | 100% | 100% | 100% | 0% |
| loin | 100% | 100% | 100% | 100% | 100% | 100% | 0% |
| lunettes | 100% | 100% | 100% | 100% | 100% | 100% | 0% |
| normal | 100% | 100% | 100% | 100% | 100% | 100% | 50% |

### Effet de MIN_FACE_SIZE (DETECTION_SCORE = 0.85)

| Situation | min 20px | min 30px | min 40px * | min 60px | min 80px | min 100px |
|---|---|---|---|---|---|---|
| angle | 100% | 100% | 100% | 100% | 100% | 100% |
| faible_lumiere | 100% | 100% | 100% | 100% | 100% | 100% |
| loin | 100% | 100% | 100% | 80% | 30% | 0% |
| lunettes | 100% | 100% | 100% | 100% | 100% | 100% |
| normal | 100% | 100% | 100% | 100% | 100% | 100% |

\* = valeur actuelle dans `config.py`.
