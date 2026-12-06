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
RAW_DIR = DATA_DIR / "raw"                  # photos brutes : data/raw/<ID>/inscription/ et data/raw/<ID>/test/
IDENTITIES_CSV = DATA_DIR / "identites.csv" # identifiant,nom : fichier LOCAL, ignoré par Git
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
# Identifiants anonymes. Les noms de dossiers dans data/raw/ doivent correspondre
# à ces identifiants. Le lien identifiant -> nom est uniquement dans data/identites.csv.
TEAM = ["ID_01", "ID_02", "ID_03", "ID_04", "ID_05", "ID_06"]
UNKNOWN_LABEL = "Inconnu"      # étiquette affichée quand personne ne correspond
UNKNOWN_FOLDER = "unknown"     # dossier des personnes extérieures (jeu de test négatif)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# --------------------------------------------------------------------------
# Modèles (facenet-pytorch) : MTCNN pour la détection, FaceNet pour les embeddings.
# Les poids de FaceNet (~107 Mo) se téléchargent seuls au premier usage
# (python -m src.models pour le faire à l'avance).
# --------------------------------------------------------------------------
DEVICE = "cpu"                   # pas de carte graphique nécessaire
FACENET_PRETRAINED = "vggface2"  # poids de InceptionResnetV1
EMBEDDING_DIM = 512              # taille des vecteurs produits par FaceNet
MTCNN_MIN_FACE_SIZE = 20         # taille minimale interne de MTCNN (le vrai filtre est MIN_FACE_SIZE)
MTCNN_THRESHOLDS = (0.6, 0.7, 0.7)   # seuils des 3 étages de MTCNN (valeurs par défaut)

# --------------------------------------------------------------------------
# Détection / prétraitement
# --------------------------------------------------------------------------
DETECTION_SCORE = 0.90       # confiance minimale du détecteur (probabilité MTCNN)
MIN_FACE_SIZE = 40           # taille minimale (pixels), appliquée après MTCNN ; 60 perdait 2/10 visages à ~2 m (cf. docs/detection_resultats_mtcnn.md)
DETECTION_MAX_SIDE = 960     # les grandes images sont réduites avant détection (vitesse)
FACE_SIZE = 160              # taille du visage donné à FaceNet (160x160)
FACE_MARGIN = 14             # marge (pixels dans l'image 160x160) ajoutée autour de la boîte, comme MTCNN
# Préparation du visage avant FaceNet :
#   "crop"      : recadrage de la boîte avec marge (ce que FaceNet a vu à l'entraînement)
#   "landmarks" : alignement par les 5 points (yeux, nez, coins de la bouche)
ALIGN_METHOD = "crop"

# --------------------------------------------------------------------------
# Reconnaissance
# --------------------------------------------------------------------------
# Similarité cosinus minimale pour accepter une identité (distance cosinus = 1 - similarité).
# Point de départ pour FaceNet : à affiner avec `python -m src.evaluation.evaluate`.
MATCH_THRESHOLD = 0.50
TOP_K = 1                    # ANCIEN : à supprimer quand le recognizer utilisera l'embedding moyen

# --------------------------------------------------------------------------
# Inscription et test (photos séparées, cf. cahier des charges)
# --------------------------------------------------------------------------
ENROLL_DIRNAME = "inscription"   # sous-dossier des photos d'inscription
TEST_DIRNAME = "test"            # sous-dossier des photos de test (autre moment / autre salle)
ENROLL_MIN, ENROLL_MAX = 20, 25  # nombre attendu de photos d'inscription
TEST_MIN, TEST_MAX = 5, 10       # nombre attendu de photos de test
ENROLL_DEFAULT_COUNT = 25        # capture_webcam --mode inscription
TEST_DEFAULT_COUNT = 10          # capture_webcam --mode test
CAPTURE_INTERVAL_S = 1.5         # secondes entre deux photos

# --------------------------------------------------------------------------
# Ancien jeu de test (découpage aléatoire) : ANCIEN, à supprimer quand
# train.py / utils.py n'utiliseront plus split_files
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