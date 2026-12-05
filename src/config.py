"""Configuration centrale du projet FaceTeam.

Tous les chemins et paramètres réglables sont ici : personne ne doit mettre
de "valeur magique" ailleurs dans le code.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Chemins
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                  # photos brutes : data/raw/<prenom>/*.jpg
PROCESSED_DIR = DATA_DIR / "processed"      # visages recadrés/alignés
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
DB_PATH = EMBEDDINGS_DIR / "db.faceteam"    # base d'embeddings (éventuellement chiffrée)
MODELS_DIR = ROOT / "models"
LOG_DIR = ROOT / "logs"
ATTENDANCE_CSV = LOG_DIR / "attendance.csv"
FIGURES_DIR = ROOT / "docs" / "figures"
SECRET_KEY_PATH = ROOT / "secret.key"       # clé de chiffrement (jamais sur GitHub)

# --------------------------------------------------------------------------
# Équipe
# --------------------------------------------------------------------------
# Les noms de dossiers dans data/raw/ doivent correspondre à ces prénoms
# (en minuscules, sans accents).
TEAM = ["asma", "hind", "hafsa", "safae", "khadija", "nassima"]
UNKNOWN_LABEL = "Inconnu"      # étiquette affichée quand personne ne correspond
UNKNOWN_FOLDER = "unknown"     # dossier des personnes extérieures (jeu de test négatif)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# --------------------------------------------------------------------------
# Modèles (OpenCV Zoo) : téléchargés automatiquement au premier lancement
# --------------------------------------------------------------------------
YUNET_FILE = "face_detection_yunet_2023mar.onnx"     # détection
SFACE_FILE = "face_recognition_sface_2021dec.onnx"   # embeddings (128 dimensions)
MODEL_URLS = {
    YUNET_FILE: "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + YUNET_FILE,
    SFACE_FILE: "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/" + SFACE_FILE,
}
# Taille minimale attendue (octets) : détecte un téléchargement incomplet.
MODEL_MIN_SIZE = {YUNET_FILE: 100_000, SFACE_FILE: 10_000_000}

# --------------------------------------------------------------------------
# Détection / prétraitement
# --------------------------------------------------------------------------
DETECTION_SCORE = 0.85       # confiance minimale du détecteur
MIN_FACE_SIZE = 40           # taille minimale (pixels) ; 60 perdait 2/10 visages à ~2 m (cf. docs/detection_resultats.md)
DETECTION_MAX_SIDE = 960     # les grandes images sont réduites avant détection (vitesse)
FACE_SIZE = 112              # taille du visage aligné (entrée du modèle SFace)
FACE_MARGIN = 0.20           # marge autour de la boîte (recadrage sans landmarks)

# --------------------------------------------------------------------------
# Reconnaissance
# --------------------------------------------------------------------------
# Similarité cosinus minimale pour accepter une identité. Point de départ :
# à régler avec `python -m src.evaluation.evaluate` (courbe FAR/FRR).
MATCH_THRESHOLD = 0.40
TOP_K = 1                    # nombre de meilleures photos moyennées par personne

# --------------------------------------------------------------------------
# Jeu de test
# --------------------------------------------------------------------------
TEST_RATIO = 0.20            # part des photos de chaque personne réservée au test
SPLIT_SEED = 42              # même découpage pour toute l'équipe

# --------------------------------------------------------------------------
# Contrôle qualité des photos
# --------------------------------------------------------------------------
QUALITY_MIN_IMAGE_SIDE = 200
QUALITY_MIN_SHARPNESS = 30.0     # variance du Laplacien du visage (flou en dessous)

# --------------------------------------------------------------------------
# Anti-spoofing (heuristique basique, à calibrer avec --debug)
# --------------------------------------------------------------------------
LIVENESS_WINDOW = 20             # nombre d'images analysées
LIVENESS_MIN_MOTION = 0.010      # mouvement non rigide minimal des points du visage
LIVENESS_MIN_SHARPNESS = 20.0
