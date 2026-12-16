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
| 1. Détection (MTCNN) | Trouve où sont les visages et leurs 5 points (yeux, nez, coins de la bouche) | On ne compare que le visage, pas le décor |
| 2. Recadrage / alignement | Découpe le visage avec une marge et le ramène à 160x160 (`ALIGN_METHOD = "crop"`), ou le redresse avec ses 5 points (`"landmarks"`) | FaceNet a appris sur des visages recadrés de la même façon |
| 3. Anti-spoofing | Vérifie que le visage « bouge comme un vrai » | Éviter qu'une photo devant la caméra soit acceptée |
| 4. Embedding (FaceNet) | Transforme le visage en vecteur de 512 nombres | Deux photos de la même personne donnent des vecteurs proches |
| 5. Reconnaissance | Compare aux vecteurs de la base, applique un seuil | Sous le seuil, on répond « Inconnu » |

Les modèles viennent de `facenet-pytorch` (MTCNN pour la détection, FaceNet pour les embeddings,
sur CPU) ; les poids de FaceNet (~107 Mo) se téléchargent seuls au premier lancement.

## Notre méthode de travail : les photos restent chez chacune

**Les photos ne quittent jamais l'ordinateur de leur propriétaire.** Chacune transforme ses
propres photos en un petit fichier de nombres (`<prenom>.faceteam`), et seul ce fichier est
partagé sur le Drive privé. Une personne fusionne ensuite les 6 fichiers en une seule base.

```
Chez chacune :   photos  ->  check_quality  ->  train  ->  <prenom>.faceteam  ->  Drive privé
Chez Asma :      6 fichiers .faceteam  ->  merge  ->  db.faceteam  ->  evaluate / application
```

*Pourquoi : c'est le principe de minimisation des données. Les photos de visages sont des
données biométriques sensibles ; les vecteurs suffisent pour reconnaître, et ne permettent pas
de reconstruire une photo.* Les vecteurs identifient quand même une personne : le Drive reste privé.

## Installation

Python 3.9 ou plus récent.

```bash
git clone <url-du-depot>
cd faceteam
git checkout develop
python -m venv .venv
# Windows :  .venv\Scripts\activate          Linux/Mac :  source .venv/bin/activate
pip install -r requirements.txt
pip install facenet-pytorch==2.6.0 --no-deps
python -m src.models          # vérifie l'installation et télécharge les poids FaceNet (~107 Mo)
python -m pytest              # tous les tests doivent être verts
```

*Pourquoi `--no-deps` :* `facenet-pytorch` 2.6 déclare des versions trop anciennes de torch, numpy et
Pillow ; on l'installe donc sans ses dépendances, qui viennent de `requirements.txt`.

Si l'installation est trop lente : `pip install --default-timeout=120 --retries 10 -r requirements.txt`.

> **Changement de modèle :** les anciens fichiers `.faceteam` (SFace, 128 dimensions) ne sont plus
> compatibles avec FaceNet (512 dimensions). Chacune doit relancer `train` et redéposer son fichier.

## Utilisation, dans l'ordre

### A. Chacune, chez elle

**1. Prendre 30 à 50 photos** de soi, seule dans l'image, avec des angles, expressions et lumières variés.
Webcam du PC de préférence (c'est elle qu'on utilise en démo), complétée par quelques photos de téléphone en **JPG**
(les photos iPhone en HEIC ne sont pas lues : Réglages → Appareil photo → Formats → « Le plus compatible »).
```bash
python -m src.data_collection.capture_webcam --name asma
```
Appuie sur ESPACE, suis les consignes à l'écran. Les photos vont dans `data/raw/asma/`.
Ton dossier `data/raw/` ne doit contenir **que ton propre dossier**.

**2. Contrôler la qualité** (photos floues, sans visage, ou avec 2 personnes)
```bash
python -m src.data_collection.check_quality --person asma --move-bad
```
Envoie à celle qui prépare le rapport le nombre de photos OK / rejetées. Vise au moins 30 photos OK.

**3. Construire son fichier d'embeddings**
```bash
python -m src.recognition.train --out data/embeddings/asma.faceteam
```
Le message « pas de dossier pour : hind, hafsa... » est normal : tu n'as que ton dossier.
20 % de tes photos sont mises de côté pour le test.
*Pour chiffrer le fichier :* place d'abord le `secret.key` partagé par l'équipe à la racine du projet,
puis ajoute `--encrypt`. Ne laisse **jamais** `train --encrypt` créer ta propre clé : les fichiers
ne pourraient plus être fusionnés.

**4. Déposer sur le Drive uniquement** `data/embeddings/<prenom>.faceteam`. Jamais les photos.

**Nassima** fait pareil pour les personnes extérieures (15 à 30 photos, avec leur accord), dans
`data/raw/unknown/` : `train --out data/embeddings/unknown.faceteam`.
*Pourquoi `unknown` : sans inconnus, on ne peut pas mesurer si le système rejette bien les étrangers.*

### B. Asma (intégration), une fois les 6 fichiers déposés

**5. Fusionner** : télécharger tous les `.faceteam` du Drive dans `data/embeddings/`, puis
```bash
python -m src.recognition.merge
python -m src.recognition.merge --encrypt      # base finale chiffrée (secret.key)
```
La fusion affiche le nombre de photos par personne, refuse un même prénom présent dans deux fichiers,
et crée `data/embeddings/db.faceteam`.

**6. Évaluer** (précision, matrice de confusion, FAR/FRR, seuil conseillé)
```bash
python -m src.evaluation.evaluate
```
Résultats dans `docs/figures/` (rapport texte + 2 graphiques à mettre dans le rapport).

**7. Lancer l'application temps réel** (chacune peut le faire avec le même `db.faceteam`)
```bash
python -m src.ui.app                   # touche q pour quitter
python -m src.ui.app --no-liveness     # sans anti-spoofing
python -m src.ui.app --debug           # affiche le score de mouvement (calibrage)
python -m src.ui.predict_image photo.jpg    # sur une photo de groupe
```
Le journal de présence est écrit dans `logs/attendance.csv` (une ligne par personne et par jour).

**8. Interface web de contrôle d'assiduité (Streamlit), pour la démonstration**
```bash
streamlit run src/ui/streamlit_app.py          # si "streamlit" n'est pas reconnu : python -m streamlit run src/ui/streamlit_app.py
```
Le navigateur s'ouvre sur la page de contrôle (interface volontairement simple : fonctions principales seulement) :
1. **Démarrer le contrôle** : la webcam s'active ; chaque étudiante reconnue (et vivante) passe en « Présent » en direct.
2. **Arrêter le contrôle** : résumé des présents/absents et deux graphiques (présents/absents, qui est arrivé et quand).
3. **Confirmation de l'enseignant** : pour chaque personne, « Automatique », « Valider présent » ou « Marquer absent », puis « Confirmer la liste de présence ».
4. **Télécharger le CSV** (disponible une fois la liste confirmée par l'enseignant) (`date, heure, identifiant, statut, score, source`), sans tableau à l'écran.

Navigation dans la barre latérale (fond clair, texte sombre, logo en haut) :
- **Contrôle en direct** : trois cartes (présents, absents, taux) et la liste de la séance.
- **Analyse de photo** : reconnaissance des visages d'une ou plusieurs images (photo de groupe).
- **Données et évaluation** : précision, FAR, FRR, courbe d'erreurs (un clic règle le seuil) et matrice de confusion.

Le menu de gauche règle seulement le seuil de similarité, l'anti-usurpation et le numéro de caméra.
L'écran affiche toujours les prénoms, jamais les identifiants (le CSV garde les identifiants) :
`ID_01 = Hafsa, ID_02 = Asma, ID_03 = Safae, ID_04 = Nassima, ID_05 = Hind, ID_06 = Khadija`
(définis dans `TEAM_NAMES`, `src/ui/web.py`, et dans `data/identites.csv`).
Aucune image n'est enregistrée : seuls l'identifiant, l'heure et le statut sont écrits.

## Règle importante : tout le monde utilise le même code

Les vecteurs ne sont comparables que s'ils viennent **du même modèle et de la même version du code**.
Avant de lancer `train`, fais `git pull origin develop`. Si quelqu'une modifie le détecteur, l'alignement
ou le modèle, **toute l'équipe doit relancer `train`** et redéposer son fichier.
Gardez aussi la même version d'OpenCV (fixée dans `requirements.txt`).

## Structure

```
faceteam/
├── data/                 # photos, visages recadrés, fichiers .faceteam (ignoré par Git)
├── models/               # modèles .onnx téléchargés (ignoré par Git)
├── logs/                 # journal de présence (ignoré par Git)
├── src/
│   ├── config.py         # TOUS les paramètres (seuils, chemins, équipe)
│   ├── pipeline.py       # assemble les modules
│   ├── data_collection/  # capture_webcam.py, check_quality.py
│   ├── detection/        # detector.py, preprocess.py
│   ├── recognition/      # embedder.py, store.py, recognizer.py, train.py, merge.py
│   ├── antispoofing/     # liveness.py
│   ├── ui/               # app.py, predict_image.py, attendance.py, drawing.py + interface web : streamlit_app.py, web.py, session.py, live.py, dashboard.py
│   ├── evaluation/       # evaluate.py, plots.py
│   └── security.py       # chiffrement des fichiers d'embeddings
├── tests/                # tests automatiques (pytest)
└── docs/                 # rapport, figures, workflow d'équipe
```

## Le contrat entre modules

Chacune peut modifier l'intérieur de son module **tant que ces signatures restent identiques** :

```python
FaceDetector().detect(image_bgr)        -> [(x, y, w, h), ...]
FaceDetector().detect_faces(image_bgr)  -> [Detection(box, confidence, landmarks (5, 2)), ...]
FaceEmbedder().embed(face)              -> vecteur normalisé (512,)
FaceEmbedder().embed_batch(faces)       -> matrice normalisée (n, 512)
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

- Les photos sont des **données biométriques** : elles restent sur l'ordinateur de leur propriétaire, jamais sur GitHub ni sur le Drive (`data/` est dans `.gitignore`).
- Les fichiers `.faceteam` (vecteurs) se partagent uniquement sur le Drive **privé** de l'équipe, de préférence chiffrés.
- **Consentement** de chaque personne photographiée, y compris celles du dossier `unknown/`.
- `secret.key` se partage en privé, jamais sur GitHub ni sur le Drive des fichiers.
- Le journal ne contient que date, heure, nom et score : jamais d'image.
- Biais connus à documenter : les modèles marchent moins bien en faible lumière, avec un fort angle, un masque ou certains types de peau.

## Limites honnêtes (à écrire dans le rapport)

- L'anti-spoofing est une **heuristique basique** : il bloque une photo posée immobile, pas une vidéo rejouée ni une photo qu'on agite devant la caméra. Un vrai système utiliserait un modèle de liveness dédié ou une caméra de profondeur.
- Avec 6 personnes et quelques dizaines de photos chacune, les chiffres de précision sont indicatifs, pas une garantie.

## Dépannage

| Problème | Solution |
|---|---|
| `facenet-pytorch n'est pas installé` | `pip install facenet-pytorch==2.6.0 --no-deps` dans l'environnement virtuel |
| Téléchargement des poids FaceNet impossible | Télécharger le fichier à la main (le lien et le dossier de destination sont affichés par `python -m src.models`) |
| `Impossible d'ouvrir la caméra` | Ajouter `--camera 1` (ou 2) |
| L'application est lente | `--skip 3` ou `--skip 4` |
| Photos iPhone « illisibles » | Elles sont en HEIC : passer l'iPhone en « Le plus compatible » ou convertir en JPG |
| Trop de « Inconnu » pour les membres | Plus de photos variées ; vérifier avec `evaluate` ; baisser `MATCH_THRESHOLD` |
| Un membre est confondu avec un autre | Plus de photos de bonne qualité ; monter `MATCH_THRESHOLD` |
| `La base est chiffrée` | Placer `secret.key` à la racine ou définir `FACETEAM_KEY` |
| `apparaît dans deux fichiers` (merge) | Un même prénom est dans deux `.faceteam` : n'en garder qu'un |
| `Dimensions d'embeddings différentes` (merge) | Fichiers créés avec un autre modèle : tout le monde relance `train` avec le même code |