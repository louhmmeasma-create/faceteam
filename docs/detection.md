# Module détection : tests et réglages retenus

**Responsable :** Hind (branche `feature/detection`)
**Détecteur :** YuNet (OpenCV), fichier `src/detection/detector.py`
**Réglages concernés :** `DETECTION_SCORE` et `MIN_FACE_SIZE` dans `src/config.py`

## 1. Réglages retenus

| Paramètre | Avant | Après | Décision |
|---|---|---|---|
| `DETECTION_SCORE` | 0.85 | **0.85** | Inchangé |
| `MIN_FACE_SIZE` | 60 px | **40 px** | Abaissé |

**`DETECTION_SCORE` = 0.85 (inchangé).** Dans toutes les situations testées, le
détecteur donne une confiance d'au moins 0.92 au vrai visage. Entre 0.5 et 0.9, le
taux de détection ne change pas, et aucun faux visage n'apparaît, même à 0.5. À 0.95,
presque tous les visages sont perdus. La valeur 0.85 laisse donc une marge
confortable sans accepter de faux visages.

**`MIN_FACE_SIZE` = 40 px (au lieu de 60).** À environ 2 m de la caméra, le visage
mesure entre 51 et 72 px. Avec 60 px, 2 photos sur 10 étaient rejetées alors que le
visage avait bien été détecté (confiance ≥ 0.92). Avec 40 px, les 10 photos passent,
toujours sans faux visage. Ce réglage aide aussi pour les photos de groupe, où les
visages sont plus petits.

## 2. Méthode

- Script : `python -m src.detection.benchmark` (ajouté dans `src/detection/benchmark.py`).
- 5 situations, 10 photos chacune, prises à la webcam par Hind dans la même séance,
  rangées dans `data/detection_tests/<situation>/` (jamais sur Git) :
  `normal`, `faible_lumiere`, `lunettes`, `angle`, `loin`.
- Le détecteur est lancé une fois avec des seuils très bas, puis chaque réglage est
  simulé en filtrant les résultats. On mesure :
  - le **taux de détection** : % de photos où le visage est trouvé ;
  - les **doublons** : % de photos avec un visage en trop (faux visage probable).
- Option `--annotate` : enregistre les photos avec les cadres (vert = gardé,
  rouge = rejeté) pour vérifier les échecs à l'œil.

Tableaux complets : [`detection_resultats.md`](detection_resultats.md).

## 3. Résultats principaux

| Situation | Confiance min | Taille min (px) | Taille moy. (px) | Détection (score 0.85, min 40 px) |
|---|---|---|---|---|
| normal | 0.95 | 151 | 154 | 100 % |
| faible lumière | 0.94 | 152 | 158 | 100 % |
| lunettes | 0.93 | 144 | 150 | 100 % |
| angle | 0.93 | 126 | 143 | 100 % |
| loin (~2 m) | 0.92 | 51 | 72 | 100 % (80 % avec l'ancien réglage de 60 px) |

Aucun faux visage n'a été détecté, quel que soit le réglage testé.

## 4. Contrôle qualité des photos

Résultats de `python -m src.data_collection.check_quality --person <prenom>`.
Chacune lance le contrôle sur ses propres photos (les photos ne sont pas partagées).

| Membre | Photos | Valides | Rejetées | Raisons des rejets |
|---|---|---|---|---|
| Hind | 50 | 50 | 0 | - |
| Asma | | | | |
| Hafsa | | | | |
| Safae | | | | |
| Khadija | | | | |
| Nassima | | | | |
| unknown | | | | |

Pour Hind, `train` a aussi utilisé les 50 photos (0 sans visage, 0 illisible).

## 5. Limites des tests

- **Une seule personne testée** (Hind), 10 photos par situation : les pourcentages
  sont indicatifs.
- **Conditions peu extrêmes** : la confiance reste à 0.94 en faible lumière et à 0.93
  avec la tête tournée, presque comme en conditions normales. Les cas vraiment
  difficiles (pièce presque noire, profil complet à 90°) n'ont pas été testés : la
  limite du détecteur n'est donc pas mesurée.
- **Photo de groupe** : pas encore testée (prévu avec des personnes volontaires).
- **Détecter n'est pas reconnaître** : un visage de 40 px est agrandi à 112 px avant
  le calcul de l'embedding, il devient donc plus flou. Il est détecté, mais il peut
  être moins bien reconnu. À vérifier avec `evaluate` (Safae, Nassima).

## 6. Pour reproduire

```bash
python -m src.data_collection.capture_webcam --raw-dir data/detection_tests --name <situation> --count 10 --interval 1.5
python -m src.detection.benchmark --annotate --out docs/detection_resultats.md
```
