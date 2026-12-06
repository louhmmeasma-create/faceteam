"""Fonctions utilitaires partagées (lecture d'images, découpage train/test)."""
import random
from pathlib import Path

import cv2
import numpy as np

from src import config


def list_images(folder):
    """Retourne la liste triée des images d'un dossier (vide si le dossier n'existe pas)."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in config.IMAGE_EXTENSIONS)


def list_enroll_test(person_dir):
    """Retourne (photos_inscription, photos_test) d'un identifiant.

    Attend data/raw/<ID>/inscription/ et data/raw/<ID>/test/ ; un dossier absent
    donne une liste vide.
    """
    person_dir = Path(person_dir)
    return (
        list_images(person_dir / config.ENROLL_DIRNAME),
        list_images(person_dir / config.TEST_DIRNAME),
    )


def read_image(path):
    """Lit une image en BGR. Retourne None si illisible.

    On passe par np.fromfile car cv2.imread échoue sous Windows quand le chemin
    contient des accents.
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except OSError:
        return None


def write_image(path, image_bgr):
    """Écrit une image (compatible chemins avec accents). Retourne True si OK."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(path.suffix or ".jpg", image_bgr)
    if not ok:
        return False
    buffer.tofile(str(path))
    return True


def box_area(box):
    """Aire d'une boîte (x, y, w, h)."""
    return box[2] * box[3]


def face_sharpness(image_bgr, box):
    """Netteté du visage : variance du Laplacien sur le visage ramené à 96x96 (basse = flou)."""
    x, y, w, h = box
    crop = image_bgr[max(0, int(y)):int(y + h), max(0, int(x)):int(x + w)]
    if crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def split_files(files, test_ratio=config.TEST_RATIO, seed=config.SPLIT_SEED, min_for_test=5):
    """Sépare une liste de fichiers en (train, test) de façon reproductible.

    ANCIEN : sera supprimé quand train.py utilisera list_enroll_test.
    Avec moins de `min_for_test` fichiers, tout part en entraînement (pas de test).
    """
    files = sorted(files)
    if len(files) < min_for_test or test_ratio <= 0:
        return files, []
    shuffled = files[:]
    random.Random(seed).shuffle(shuffled)
    n_test = max(1, int(round(len(files) * test_ratio)))
    return sorted(shuffled[n_test:]), sorted(shuffled[:n_test])