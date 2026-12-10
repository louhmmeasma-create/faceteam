# Module détection : tests et réglages retenus

**Responsable :** Hind (branche `feature/detection`)
**Détecteur :** MTCNN (`facenet-pytorch`), fichier `src/detection/detector.py`, comme demandé par le
cahier des charges. Il remplace YuNet (OpenCV), utilisé dans la première version du projet.
**Réglages concernés :** `DETECTION_SCORE` et `MIN_FACE_SIZE` dans `src/config.py`

## 1. Réglages retenus

| Paramètre | Valeur initiale | Valeur retenue | Décision |
|---|---|---|---|
| `DETECTION_SCORE` | 0.90 | **0.90** | Inchangé |
| `MIN_FACE_SIZE` | 60 px | **40 px** | Abaissé |

**`DETECTION_SCORE` = 0.90 (inchangé).** MTCNN donne une confiance de 1.00 (arrondie) au vrai visage
dans toutes les situations testées. Entre 0.5 et 0.99, le taux de détection est identique, et aucun
faux visage n'apparaît, même à 0.5. La valeur 0.90 ne fait perdre aucun vrai visage et garde une
protection contre d'éventuels faux visages (motifs, ombres) dans des scènes plus chargées.

**`MIN_FACE_SIZE` = 40 px (au lieu de 60).** À environ 2 m de la caméra, le visage mesure entre 52 et
73 px. Avec 60 px, 2 photos sur 10 étaient rejetées alors que MTCNN avait bien détecté le visage
(confiance 1.00). Avec 40 px, les 10 photos passent, toujours sans faux visage. Le filtre est appliqué
après MTCNN, dont la taille minimale interne est de 20 px (`MTCNN_MIN_FACE_SIZE`).

## 2. Méthode

- Script : `python -m src.detection.benchmark` (`src/detection/benchmark.py`).
- 5 situations, 10 photos chacune, prises à la webcam par Hind dans la même séance, rangées dans
  `data/detection_tests/<situation>/` (jamais sur Git) :
  `normal`, `faible_lumiere`, `lunettes`, `angle`, `loin`.
- Le détecteur est lancé une fois avec des seuils très bas, puis chaque réglage est simulé en
  filtrant les résultats. On mesure :
  - le **taux de détection** : % de photos où le visage est trouvé ;
  - les **doublons** : % de photos avec un visage en trop (faux visage probable).
- Option `--annotate` : enregistre les photos avec les cadres (vert = gardé, rouge = rejeté) pour
  vérifier les échecs à l'œil.
- Les **mêmes photos** ont été analysées avec les deux détecteurs, ce qui permet de les comparer.

Tableaux complets : [`detection_resultats_mtcnn.md`](detection_resultats_mtcnn.md) (MTCNN) et
[`detection_resultats.md`](detection_resultats.md) (YuNet, première version).

## 3. Résultats avec MTCNN

| Situation | Confiance min | Taille min (px) | Taille moy. (px) | Détection (score 0.90, min 40 px) |
|---|---|---|---|---|
| normal | 1.00 | 153 | 156 | 100 % |
| faible lumière | 1.00 | 153 | 165 | 100 % |
| lunettes | 1.00 | 145 | 153 | 100 % |
| angle | 1.00 | 119 | 144 | 100 % |
| loin (~2 m) | 1.00 | 52 | 73 | 100 % (80 % avec l'ancien réglage de 60 px) |

Effet de `MIN_FACE_SIZE` sur la situation « loin » (score 0.90) :

| min 20 px | min 30 px | **min 40 px** | min 60 px | min 80 px | min 100 px |
|---|---|---|---|---|---|
| 100 % | 100 % | **100 %** | 80 % | 30 % | 10 % |

Aucun faux visage n'a été détecté, quel que soit le réglage testé.

## 4. Comparaison YuNet / MTCNN (mêmes photos)

| Situation | Confiance min YuNet | Confiance min MTCNN | Détection YuNet | Détection MTCNN |
|---|---|---|---|---|
| normal | 0.95 | 1.00 | 100 % | 100 % |
| faible lumière | 0.94 | 1.00 | 100 % | 100 % |
| lunettes | 0.93 | 1.00 | 100 % | 100 % |
| angle | 0.93 | 1.00 | 100 % | 100 % |
| loin (min 40 px) | 0.92 | 1.00 | 100 % | 100 % |

- Les deux détecteurs trouvent **tous les visages** de ces photos, sans faux visage.
- MTCNN est **plus confiant** (1.00 contre 0.92 à 0.95). Il donne aussi les 5 points du visage
  (yeux, nez, coins de la bouche), utilisés pour l'alignement et la vivacité.
- Pour la taille minimale, les deux détecteurs mènent à la **même conclusion** (40 px) : ce réglage
  dépend de la distance à la caméra, pas du détecteur.
- Contrepartie : MTCNN est plus lent sur processeur. Détection + embedding FaceNet ≈ 0,18 s par image,
  ce qui reste bien sous l'objectif de 2 s du cahier des charges.

## 5. Contrôle qualité des photos

Résultats de `python -m src.data_collection.check_quality --person <ID>`, avec le protocole du cahier
des charges : 25 photos d'inscription et 10 photos de test, prises lors d'une **séance séparée** (autre
jour ou autre pièce). Chacune lance le contrôle sur ses propres photos : les photos ne sont jamais
partagées, seuls les fichiers d'embeddings `.faceteam` le sont (Drive privé). Les membres sont
désignés par leur identifiant (anonymisation).

| Identifiant | Inscription valides | Test valides | Rejetées | Fichier `.faceteam` déposé |
|---|---|---|---|---|
| ID_01 | 25/25 | 10/10 | 0 | oui |
| ID_02 | 25/25 | 10/10 | 0 | oui |
| ID_03 | 25/25 | 10/10 | 0 | oui |
| ID_04 | 25/25 | 10/10 | 0 | oui |
| ID_05 | 25/25 | 10/10 | 0 | oui |
| ID_06 | 25/25 | 10/10 | 0 | oui |
| **Total** | **150/150** | **60/60** | **0** | **6/6** |
| unknown (4 personnes extérieures) | - | 40/40 | 0 | oui |

**Bilan :** 210 photos sur 210 sont valides pour l'équipe, et 40 sur 40 pour les personnes extérieures (un seul visage net, détecté par MTCNN), sans aucune photo à
refaire. Le protocole de prise de vue (distance de 50 cm à 1 m, lumière de face, consignes à l'écran)
suffit donc à obtenir des données exploitables du premier coup.

**Remarque :** un taux de 100 % montre que les photos sont de bonne qualité, mais aussi que les
critères du contrôle (un seul visage, netteté minimale, taille minimale) sont peu exigeants. La vraie
difficulté est mesurée ensuite par l'évaluation, sur les photos de test prises dans d'autres conditions.

## 6. Limites des tests

- **Une seule personne testée** (Hind), 10 photos par situation : les pourcentages sont indicatifs.
- **Conditions peu extrêmes** : la confiance reste maximale en faible lumière et avec la tête
  tournée. Les cas vraiment difficiles (pièce presque noire, profil complet à 90°) n'ont pas été
  testés : la limite du détecteur n'est donc pas mesurée.
- **Un seul visage à la fois** : conforme aux limites fixées par le cahier des charges, les photos de
  groupe n'ont pas été testées.
- **Détecter n'est pas reconnaître** : un visage de 40 px est agrandi à 160 px avant le calcul de
  l'embedding, il devient donc plus flou. Il est détecté, mais il peut être moins bien reconnu.
  À vérifier avec `evaluate`.

## 7. Pour reproduire

```bash
python -m src.data_collection.capture_webcam --raw-dir data/detection_tests --name <situation> --count 10 --interval 1.5
python -m src.detection.benchmark --annotate --out docs/detection_resultats_mtcnn.md
```
