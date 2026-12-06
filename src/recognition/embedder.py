"""Transformation d'un visage en vecteur (embedding) avec FaceNet (facenet-pytorch).

Contrat d'équipe :
    FaceEmbedder().embed(face_bgr)       -> np.ndarray (512,) normalisé
    FaceEmbedder().embed_batch(faces)    -> np.ndarray (n, 512) normalisée

`face_bgr` est le visage 160x160 produit par `src.detection.preprocess.preprocess_face`.
Il est converti en RGB puis normalisé comme à l'entraînement de FaceNet
(`fixed_image_standardization` : (x - 127.5) / 128).

Idée : deux photos de la même personne donnent deux vecteurs proches ;
deux personnes différentes donnent des vecteurs éloignés.
"""
import cv2
import numpy as np

from src import config
from src.recognition.similarity import l2_normalize

EMBEDDING_DIM = config.EMBEDDING_DIM


def prepare_batch(faces_bgr, size=config.FACE_SIZE):
    """Visages BGR -> tableau float32 (n, 3, size, size) en RGB standardisé."""
    batch = []
    for face in faces_bgr:
        face = np.asarray(face)
        if face.shape[:2] != (size, size):
            face = cv2.resize(face, (size, size), interpolation=cv2.INTER_LINEAR)
        batch.append(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
    array = np.stack(batch).astype(np.float32)
    array = (array - 127.5) / 128.0                    # fixed_image_standardization
    return np.ascontiguousarray(array.transpose(0, 3, 1, 2))


class FaceEmbedder:
    def __init__(self, model=None, batch_size=32):
        if model is None:
            from src import models
            model = models.load_facenet()
        self._model = model
        self.batch_size = max(1, int(batch_size))

    def embed_batch(self, faces):
        if len(faces) == 0:
            return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        import torch

        outputs = []
        with torch.no_grad():
            for start in range(0, len(faces), self.batch_size):
                tensor = torch.from_numpy(prepare_batch(faces[start:start + self.batch_size]))
                outputs.append(self._model(tensor).cpu().numpy())
        return l2_normalize(np.vstack(outputs).astype(np.float32))

    def embed(self, face):
        return self.embed_batch([face])[0]
