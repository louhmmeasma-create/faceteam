# FaceTeam : reconnaissance faciale d'équipe

Système qui détecte et reconnaît en temps réel les 6 membres de l'équipe
(**Asma, Hind, Hafsa, Safae, Khadija, Nassima**) et affiche « Inconnu » pour toute
autre personne. Il enregistre aussi la présence de chacune dans un fichier CSV.

> Organisation de l'équipe, branches Git, missions de chacune et checklist finale :
> voir [`docs/WORKFLOW_EQUIPE.md`](docs/WORKFLOW_EQUIPE.md).

## Comment ça marche

```
Webcam -> 1. Détection -> 2. Alignement -> 3. Anti-spoofing -> 4. Embedding -> 5. Reconnaissance -> Affichage + journal
```

| Étape | Rôle | Pourquoi |
|---|---|---|
| 1. Détection (YuNet) | Trouve où sont les visages | On ne compare que le visage, pas le décor |
| 2. Alignement | Redresse le visage avec les yeux, le nez, la bouche | Le modèle a appris sur des visages toujours placés pareil |
| 3. Anti-spoofing | Vérifie que le visage « bouge comme un vrai » | Éviter qu'une photo devant la caméra soit acceptée |
| 4. Embedding (SFace) | Transforme le visage en vecteur de 128 nombres | Deux photos de la même personne donnent des vecteurs proches |
| 5. Reconnaissance | Compare aux vecteurs de la base, applique un seuil | Sous le seuil, on répond « Inconnu » |

Les modèles viennent d'OpenCV (pas de PyTorch à installer) et se téléchargent seuls au premier lancement.

## Installation

Python 3.9 ou plus récent.

```bash
git clone <url-du-depot>
cd faceteam
python -m venv .venv
# Windows :  .venv\Scripts\activate          Linux/Mac :  source .venv/bin/activate
pip install -r requirements.txt
python -m src.models          # télécharge les 2 modèles (~37 Mo)
python -m pytest              # doit afficher uniquement des tests verts
```

## Utilisation, dans l'ordre

**1. Chacune prend ses photos** (30 à 50, avec des angles, expressions et lumières variés)
```bash
python -m src.data_collection.capture_webcam --name asma
```
Appuie sur ESPACE, suis les consignes à l'écran. Les photos vont dans `data/raw/asma/`.

**2. Contrôle qualité** (photos floues, sans visage, ou avec 2 personnes)
```bash
python -m src.data_collection.check_quality --person asma
python -m src.data_collection.check_quality --move-bad     # écarte les mauvaises photos
```

**3. Regrouper les photos de l'équipe**
Chacune partage son dossier sur un **Drive privé** ; on place tous les dossiers dans `data/raw/` :
```
data/raw/
├── asma/  hind/  hafsa/  safae/  khadija/  nassima/
└── unknown/     # 15 à 30 photos de personnes extérieures, avec leur accord
```
*Pourquoi `unknown/` ? Sans personnes inconnues, on ne peut pas mesurer si le système rejette bien les étrangers.*

**4. Construire la base d'embeddings**
```bash
python -m src.recognition.train
python -m src.recognition.train --encrypt      # base chiffrée (crée secret.key)
```
20 % des photos de chacune sont mises de côté pour le test.

**5. Évaluer** (précision, matrice de confusion, FAR/FRR, seuil conseillé)
```bash
python -m src.evaluation.evaluate
```
Résultats dans `docs/figures/` (rapport texte + 2 graphiques à mettre dans le rapport).

**6. Lancer l'application temps réel**
```bash
python -m src.ui.app                   # touche q pour quitter
python -m src.ui.app --no-liveness     # sans anti-spoofing
python -m src.ui.app --debug           # affiche le score de mouvement (calibrage)
python -m src.ui.predict_image photo.jpg    # sur une photo de groupe
```
Le journal de présence est écrit dans `logs/attendance.csv` (une ligne par personne et par jour).

## Structure

```
faceteam/
├── data/                 # photos et base (ignoré par Git)
├── models/               # modèles .onnx téléchargés (ignoré par Git)
├── logs/                 # journal de présence (ignoré par Git)
├── src/
│   ├── config.py         # TOUS les paramètres (seuils, chemins, équipe)
│   ├── pipeline.py       # assemble les modules
│   ├── data_collection/  # capture_webcam.py, check_quality.py
│   ├── detection/        # detector.py, preprocess.py
│   ├── recognition/      # embedder.py, store.py, recognizer.py, train.py
│   ├── antispoofing/     # liveness.py
│   ├── ui/               # app.py, predict_image.py, attendance.py, drawing.py
│   ├── evaluation/       # evaluate.py, plots.py
│   └── security.py       # chiffrement de la base
├── tests/                # 46 tests (pytest)
└── docs/                 # rapport, figures, workflow d'équipe
```

## Le contrat entre modules

Chacune peut modifier l'intérieur de son module **tant que ces signatures restent identiques** :

```python
FaceDetector().detect(image)            -> [(x, y, w, h), ...]
FaceEmbedder().embed(face)              -> vecteur normalisé (128,)
FaceRecognizer(...).identify(embedding) -> (nom ou "Inconnu", score)
LivenessChecker().is_live(frame, box, landmarks) -> bool
```

## Réglages importants (`src/config.py`)

| Paramètre | Effet | Comment le régler |
|---|---|---|
| `MATCH_THRESHOLD` (0.40) | Plus haut = plus strict (moins d'inconnus acceptés, plus de membres rejetés) | Courbe FAR/FRR de `evaluate` |
| `TOP_K` | Nombre de meilleures photos moyennées par personne | Comparer 1, 3, 5 avec `evaluate` |
| `DETECTION_SCORE` | Confiance minimale de détection | Baisser si trop de visages manqués |
| `LIVENESS_MIN_MOTION` | Sensibilité de l'anti-spoofing | **À calibrer** avec `--debug` (vrai visage vs photo sur téléphone) |

## Sécurité et éthique

- Photos et embeddings sont des **données biométriques** : dépôt privé, `data/` jamais poussé sur Git (déjà dans `.gitignore`).
- **Consentement** de chaque personne photographiée, y compris celles du dossier `unknown/`.
- Base chiffrable (`--encrypt`) ; `secret.key` se partage en privé, jamais sur GitHub.
- Le journal ne contient que date, heure, nom et score : jamais d'image.
- Biais connus à documenter : les modèles marchent moins bien en faible lumière, avec un fort angle, un masque ou certains types de peau.

## Limites honnêtes (à écrire dans le rapport)

- L'anti-spoofing est une **heuristique basique** : il bloque une photo posée immobile, pas une vidéo rejouée ni une photo qu'on agite devant la caméra. Un vrai système utiliserait un modèle de liveness dédié ou une caméra de profondeur.
- Avec 6 personnes et quelques dizaines de photos chacune, les chiffres de précision sont indicatifs, pas une garantie.

## Dépannage

| Problème | Solution |
|---|---|
| Téléchargement des modèles impossible | Télécharger les 2 fichiers à la main (les liens sont affichés par `python -m src.models`) et les placer dans `models/` |
| `Impossible d'ouvrir la caméra` | Ajouter `--camera 1` (ou 2) |
| L'application est lente | `--skip 3` ou `--skip 4` |
| Trop de « Inconnu » pour les membres | Plus de photos variées ; vérifier avec `evaluate` ; baisser `MATCH_THRESHOLD` |
| Un membre est confondu avec un autre | Plus de photos de bonne qualité ; monter `MATCH_THRESHOLD` |
| `La base est chiffrée` | Placer `secret.key` à la racine ou définir `FACETEAM_KEY` |
