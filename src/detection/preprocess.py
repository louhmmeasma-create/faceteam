"""Alignement et recadrage des visages.

Pourquoi aligner ? Le modèle d'embeddings a été entraîné sur des visages dont
les yeux, le nez et la bouche sont toujours aux mêmes endroits. Si on lui donne
un visage penché ou décentré, ses résultats se dégradent.
"""
import cv2
import numpy as np

from src import config

# Positions de référence (œil gauche, œil droit, nez, bouche gauche, bouche droite)
# dans une image 112x112 : même gabarit que celui du modèle SFace / ArcFace.
ARCFACE_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def align_face(image_bgr, landmarks, size=config.FACE_SIZE):
    """Aligne le visage à partir de ses 5 points (rotation + échelle + translation)."""
    source = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    target = ARCFACE_TEMPLATE_112 * (size / 112.0)
    matrix, _ = cv2.estimateAffinePartial2D(source, target, method=cv2.LMEDS)
    if matrix is None:
        raise ValueError("Impossible d'estimer l'alignement du visage.")
    return cv2.warpAffine(
        image_bgr, matrix, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def crop_face(image_bgr, box, margin=config.FACE_MARGIN, size=config.FACE_SIZE):
    """Recadre un carré autour de la boîte (utilisé quand on n'a pas de landmarks)."""
    x, y, w, h = box
    side = max(w, h) * (1.0 + 2.0 * margin)
    cx, cy = x + w / 2.0, y + h / 2.0
    scale = size / side
    matrix = np.array(
        [[scale, 0.0, -(cx - side / 2.0) * scale], [0.0, scale, -(cy - side / 2.0) * scale]],
        dtype=np.float32,
    )
    return cv2.warpAffine(
        image_bgr, matrix, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def preprocess_face(image_bgr, box, landmarks=None, size=config.FACE_SIZE):
    """Retourne le visage prêt pour l'embedder (BGR, size x size).

    Alignement par landmarks si possible, sinon simple recadrage.
    """
    if landmarks is not None:
        try:
            return align_face(image_bgr, landmarks, size)
        except ValueError:
            pass
    return crop_face(image_bgr, box, size=size)
