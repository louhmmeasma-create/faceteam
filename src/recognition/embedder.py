"""Transformation d'un visage aligné en vecteur (embedding) avec SFace (OpenCV).

Contrat d'équipe :
    FaceEmbedder().embed(face_bgr) -> np.ndarray (128,) normalisé

`face_bgr` est le visage aligné de taille 112x112 produit par
`src.detection.preprocess.preprocess_face`.

Idée : deux photos de la même personne donnent deux vecteurs proches ;
deux personnes différentes donnent des vecteurs éloignés.
"""
from pathlib import Path

import cv2
import numpy as np

from src import config, models
from src.recognition.similarity import l2_normalize

EMBEDDING_DIM = 128


class FaceEmbedder:
    def __init__(self, model_path=None):
        path = Path(model_path) if model_path else models.ensure_model(config.SFACE_FILE)
        self._model = cv2.FaceRecognizerSF.create(str(path), "")

    def embed(self, face_bgr):
        feature = self._model.feature(face_bgr)
        return l2_normalize(np.array(feature, dtype=np.float32).reshape(-1))

    def embed_batch(self, faces):
        if len(faces) == 0:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        return np.stack([self.embed(face) for face in faces])
