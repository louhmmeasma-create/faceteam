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
# Choisi avec evaluate (100 photos de test dont 40 inconnus) : plus petit seuil avec FAR <= 1 %.
# A 0.67 : précision 98 %, FAR 0 %, FRR 3,3 % (EER 4,2 % à 0.66).
MATCH_THRESHOLD = 0.67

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
# Contrôle qualité des photos
# --------------------------------------------------------------------------
QUALITY_MIN_IMAGE_SIDE = 200
QUALITY_MIN_SHARPNESS = 30.0     # variance du Laplacien du visage (flou en dessous)

# --------------------------------------------------------------------------
# Anti-spoofing : différence moyenne de pixels entre les 3 dernières images du visage
# (à calibrer avec `python -m src.ui.app --debug` : la valeur m= est cette différence)
# --------------------------------------------------------------------------
LIVENESS_FRAMES = 3              # nombre d'images comparées (cahier des charges : 3)
LIVENESS_MIN_DIFF = 5.0          # différence moyenne de pixels (0-255) minimale ; calibré le 06/12/2026 (cf. rapport)
LIVENESS_PATCH_SIZE = 64         # côté (en pixels) de la zone du visage comparée
LIVENESS_MAX_SHIFT = 6          # decalage maximal (pixels) compense entre deux images : la boite du detecteur bouge
LIVENESS_BLUR_KERNEL = 5         # taille (impaire) du flou leger qui efface le bruit de la webcam
LIVENESS_MIN_SHARPNESS = 20.0
