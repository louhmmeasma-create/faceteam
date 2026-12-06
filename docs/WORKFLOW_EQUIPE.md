# Workflow d'équipe

## 1. Mise en place (Asma, une seule fois)

1. Créer un dépôt GitHub **privé** `faceteam`.
2. Décompresser le zip dans un dossier, puis :
   ```bash
   cd faceteam
   git init
   git add .
   git commit -m "feat: squelette initial du projet"
   git branch -M main
   git remote add origin https://github.com/<compte>/faceteam.git
   git push -u origin main
   git checkout -b develop
   git push -u origin develop
   ```
3. Sur GitHub : *Settings → Collaborators* (ajouter les 5 autres), puis *Settings → Branches*
   → protéger `main` (Pull Request obligatoire).
4. Vérifier avant de pousser que `data/` ne contient aucune photo : `git status` ne doit
   afficher aucun fichier `.jpg`.

## 2. Démarrage (toutes)

```bash
git clone https://github.com/<compte>/faceteam.git
cd faceteam
git checkout develop
python -m venv .venv && .venv\Scripts\activate      # Linux/Mac : source .venv/bin/activate
pip install -r requirements.txt
pip install facenet-pytorch==2.6.0 --no-deps        # à part, sans ses dépendances
python -m src.models                                # vérifie l'installation, télécharge FaceNet (~107 Mo)
python -m pytest                                    # tout doit être vert
```

> Les anciens fichiers `.faceteam` (SFace, 128 dimensions) ne sont plus compatibles avec FaceNet
> (512 dimensions) : chacune doit relancer `train` et redéposer son fichier.

## 3. Photos et embeddings (toutes, en parallèle, chez soi)

**Les photos restent sur son ordinateur : ni GitHub, ni Drive.** On ne partage que le fichier de vecteurs.

```bash
git pull origin develop                        # même code pour tout le monde
python -m src.data_collection.capture_webcam --name <prenom>
python -m src.data_collection.check_quality --person <prenom> --move-bad
python -m src.recognition.train --out data/embeddings/<prenom>.faceteam
```
Déposer **uniquement** `data/embeddings/<prenom>.faceteam` sur le Drive privé de l'équipe.
Ton dossier `data/raw/` ne doit contenir que ton propre dossier.
Nassima fait pareil avec 15 à 30 photos de personnes extérieures consentantes, dans
`data/raw/unknown/` : `train --out data/embeddings/unknown.faceteam`.

Chiffrement (optionnel) : placer le `secret.key` partagé à la racine **avant** `train --encrypt`.
Ne jamais laisser `train` créer sa propre clé.

Si le détecteur, l'alignement ou le modèle changent, **toute l'équipe relance `train`**.

Asma rassemble ensuite les fichiers dans `data/embeddings/` et lance
`python -m src.recognition.merge` (crée `data/embeddings/db.faceteam`).

## 4. Une branche par personne

| Qui | Branche | Mission (module) |
|---|---|---|
| **Hind** | `feature/detection` | Lancer `check_quality` sur ses propres photos et rassembler les résultats de l'équipe. Tester le détecteur (groupe, faible lumière, lunettes, angle). Ajuster `DETECTION_SCORE` et `MIN_FACE_SIZE` dans `config.py`. Noter dans `docs/` les réglages retenus. |
| **Hafsa** | `feature/embeddings` | Lancer `merge` puis `evaluate` sur les fichiers du Drive. Tester l'ajout d'une copie miroir de chaque visage (augmentation) dans `train.py` et mesurer l'effet avec `evaluate` (si `train.py` change, toute l'équipe relance `train`). |
| **Khadija** | `feature/recognizer` | Régler `MATCH_THRESHOLD` et `TOP_K` avec les courbes de `evaluate`. Tester une règle « écart minimal entre la 1re et la 2e personne » dans `recognizer.py`. |
| **Safae** | `feature/antispoofing` | Calibrer `LIVENESS_MIN_MOTION` avec `--debug` : relever les scores d'un vrai visage et d'une photo sur téléphone. Tester `train --encrypt`. Rédiger la partie sécurité/éthique du rapport. |
| **Nassima** | `feature/evaluation` | Lancer `evaluate`, enregistrer les figures dans `docs/figures/`. Tester des conditions difficiles (lumière, lunettes, angle) et les ajouter au rapport sous forme de tableau. |
| **Asma** | `feature/integration` | Tester `app.py` avec la webcam, choisir `--skip`. Relire les Pull Requests, fusionner dans `develop`, préparer le merge final vers `main`. |

> Le code de base fonctionne déjà : chacune **valide, règle et améliore son module**, et
> documente ce qu'elle a mesuré. C'est ce travail mesuré qui rend le projet solide.

## 5. Cycle de travail Git (chacune)

```bash
git checkout develop
git pull origin develop
git checkout -b feature/<ton-module>

# ... tu travailles ...
git add src/ docs/
git commit -m "feat(detection): règle le score minimal à 0.90"
git push -u origin feature/<ton-module>
```
Puis sur GitHub : **Compare & pull request** → base `develop`.

**Relecture en cercle** (une personne relit la PR de la suivante) :
Asma → Hind → Hafsa → Safae → Khadija → Nassima → Asma.
Le relecteur vérifie : les tests passent (`python -m pytest`), aucune photo ni `secret.key`
dans les fichiers modifiés, `config.py` ne change que ce qui est annoncé.

**Si `develop` a avancé pendant que tu travaillais :**
```bash
git checkout develop && git pull origin develop
git checkout feature/<ton-module>
git merge develop
```

**Conflits :** ils arrivent surtout dans `src/config.py`. Règle : on ne change que ses propres
lignes, et on prévient le groupe quand on touche à un seuil.

**Messages de commit :** `feat:` (nouveauté), `fix:` (correction), `docs:`, `test:`.

## 6. Ordre des fusions dans `develop`

1. `feature/detection`
2. `feature/embeddings`
3. `feature/recognizer`
4. `feature/antispoofing`
5. `feature/evaluation`
6. `feature/integration`

*Pourquoi cet ordre : chaque module dépend de ceux qui précèdent dans le pipeline.*
Après chaque fusion : `python -m pytest`.

## 7. Test final (toute l'équipe réunie, sur `develop`)

Checklist à cocher avant de fusionner `develop` dans `main` :

- [ ] `python -m pytest` : tout est vert
- [ ] `python -m src.recognition.merge` : 6 personnes + `unknown`, au moins 30 photos utilisables chacune
- [ ] `python -m src.evaluation.evaluate` : précision et FAR/FRR notés dans le rapport
- [ ] `python -m src.ui.app` : chacune est reconnue par son prénom
- [ ] Une personne extérieure devant la caméra : affichage « Inconnu »
- [ ] Une photo sur téléphone devant la caméra : refusée (ou limite documentée)
- [ ] Photo de groupe avec `predict_image` : les 6 noms corrects
- [ ] `logs/attendance.csv` contient bien une ligne par personne reconnue
- [ ] `git status` : aucune photo, aucun `.faceteam`, aucun `secret.key`, aucun `.onnx` dans le dépôt
- [ ] Rapport complété : choix techniques, résultats, limites, éthique

Puis Pull Request `develop` → `main`, relue par une autre personne.

## 8. Plan de travail suggéré

| Semaine | Objectif |
|---|---|
| 1 | Dépôt, installation, chacune ses photos et son fichier `.faceteam`, premier `merge` |
| 2 | Missions par branche, premières mesures avec `evaluate` |
| 3 | Fusion des branches, réglage du seuil, calibrage de l'anti-spoofing |
| 4 | Test final, rapport, démo |
