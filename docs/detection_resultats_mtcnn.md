## Banc d'essai du détecteur (MTCNN)

Réglage actuel : `DETECTION_SCORE = 0.9`, `MIN_FACE_SIZE = 40`.

Cellule = % de photos où le visage est détecté ; (+x %) = photos avec un visage en trop (faux visage probable) ; dossiers « groupe » = nombre moyen de visages.

### Vue d'ensemble (meilleur visage de chaque photo)

| Situation | Photos | Confiance min | Confiance moy. | Taille min (px) | Taille moy. (px) |
|---|---|---|---|---|---|
| angle | 10 | 1.00 | 1.00 | 119 | 144 |
| faible_lumiere | 10 | 1.00 | 1.00 | 153 | 165 |
| loin | 10 | 1.00 | 1.00 | 52 | 73 |
| lunettes | 10 | 1.00 | 1.00 | 145 | 153 |
| normal | 10 | 1.00 | 1.00 | 153 | 156 |

### Effet de DETECTION_SCORE (MIN_FACE_SIZE = 40)

| Situation | score 0.5 | score 0.7 | score 0.8 | score 0.85 | score 0.9 * | score 0.95 | score 0.97 | score 0.99 |
|---|---|---|---|---|---|---|---|---|
| angle | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| faible_lumiere | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| loin | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| lunettes | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| normal | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |

### Effet de MIN_FACE_SIZE (DETECTION_SCORE = 0.9)

| Situation | min 20px | min 30px | min 40px * | min 60px | min 80px | min 100px |
|---|---|---|---|---|---|---|
| angle | 100% | 100% | 100% | 100% | 100% | 100% |
| faible_lumiere | 100% | 100% | 100% | 100% | 100% | 100% |
| loin | 100% | 100% | 100% | 80% | 30% | 10% |
| lunettes | 100% | 100% | 100% | 100% | 100% | 100% |
| normal | 100% | 100% | 100% | 100% | 100% | 100% |

\* = valeur actuelle dans `config.py`.
