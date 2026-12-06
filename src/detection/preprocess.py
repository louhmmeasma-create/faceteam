"""Préparation des visages avant FaceNet (recadrage ou alignement).

FaceNet attend un visage de 160x160. Deux méthodes, au choix dans
`config.ALIGN_METHOD` :

- "crop" (défaut) : on découpe la boîte du visage avec une petite marge, puis on
  la ramène à 160x160, exactement comme le fait MTCNN de facenet-pytorch.
  C'est le type d'image que FaceNet a vu pendant son entraînement.
- "landmarks" : on redresse le visage avec ses 5 points (yeux, nez, bouche) pour
  qu'ils tombent toujours aux mêmes endroits.

Les visages restent en BGR ici (convention OpenCV) ; la conversion en RGB et la
normalisation sont faites par l'embedder.
"""
import cv2
import numpy as np

from src import config

CROP = "crop"
LANDMARKS = "landmarks"
METHODS = (CROP, LANDMARKS)

# Positions de référence (œil gauche, œil droit, nez, bouche gauche, bouche droite)
# dans une image 112x112 (gabarit ArcFace), mises à l'échelle pour d'autres tailles.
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


def landmark_template(size=config.FACE_SIZE):
    """Gabarit des 5 points pour une image size x size."""
    return ARCFACE_TEMPLATE_112 * (size / 112.0)


def align_face(image_bgr, landmarks, size=config.FACE_SIZE):
    """Aligne le visage à partir de ses 5 points (rotation + échelle + translation)."""
    source = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
    matrix, _ = cv2.estimateAffinePartial2D(source, landmark_template(size), method=cv2.LMEDS)
    if matrix is None:
        raise ValueError("Impossible d'estimer l'alignement du visage.")
    return cv2.warpAffine(
        image_bgr, matrix, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def crop_face(image_bgr, box, margin=config.FACE_MARGIN, size=config.FACE_SIZE):
    """Découpe la boîte avec une marge, comme MTCNN, et la ramène à size x size.

    `margin` est exprimée en pixels de l'image finale (même convention que
    facenet-pytorch : avec margin=14 et size=160, la boîte occupe 146 pixels).
    """
    x, y, w, h = [float(v) for v in box]
    w, h = max(w, 1.0), max(h, 1.0)
    margin = float(margin)
    extra_w = margin * w / max(size - margin, 1.0)
    extra_h = margin * h / max(size - margin, 1.0)
    left, top = x - extra_w / 2.0, y - extra_h / 2.0
    scale_x, scale_y = size / (w + extra_w), size / (h + extra_h)
    matrix = np.array(
        [[scale_x, 0.0, -left * scale_x], [0.0, scale_y, -top * scale_y]], dtype=np.float32
    )
    return cv2.warpAffine(
        image_bgr, matrix, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def preprocess_face(image_bgr, box, landmarks=None, size=config.FACE_SIZE, method=None):
    """Retourne le visage prêt pour l'embedder (BGR, size x size).

    method : "crop" ou "landmarks" (par défaut : config.ALIGN_METHOD).
    Avec "landmarks", on revient au recadrage si les points manquent.
    """
    method = method or config.ALIGN_METHOD
    if method not in METHODS:
        raise ValueError(f"ALIGN_METHOD inconnue : {method!r} (choix : {', '.join(METHODS)}).")
    if method == LANDMARKS and landmarks is not None:
        try:
            return align_face(image_bgr, landmarks, size)
        except ValueError:
            pass
    return crop_face(image_bgr, box, size=size)
