"""Détection de visages avec MTCNN (facenet-pytorch).

Contrat d'équipe :
    FaceDetector(score_threshold=..., min_face_size=..., max_side=...)
    FaceDetector().detect(image_bgr) -> list[(x, y, w, h)]
    FaceDetector().detect_faces(image_bgr) -> list[Detection]  (avec landmarks)

L'image arrive en BGR (convention OpenCV) et est convertie en RGB pour MTCNN.
MTCNN tourne avec une petite taille minimale interne (MTCNN_MIN_FACE_SIZE) ;
le filtre `min_face_size` est appliqué ensuite, ce qui permet à
`min_face_size=0` de garder vraiment tous les visages trouvés.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from src import config


@dataclass
class Detection:
    """Un visage détecté.

    landmarks : tableau (5, 2) dans l'ordre de MTCNN
        0 = œil gauche, 1 = œil droit, 2 = nez, 3 = coin gauche de la bouche,
        4 = coin droit de la bouche (gauche/droite vus sur l'image).
    """
    box: Tuple[int, int, int, int]            # x, y, w, h
    confidence: float
    landmarks: Optional[np.ndarray] = None


class FaceDetector:
    def __init__(
        self,
        score_threshold=config.DETECTION_SCORE,
        min_face_size=config.MIN_FACE_SIZE,
        max_side=config.DETECTION_MAX_SIDE,
        mtcnn=None,
    ):
        self.score_threshold = float(score_threshold)
        self.min_face_size = min_face_size
        self.max_side = max_side
        if mtcnn is None:
            from src import models
            mtcnn = models.load_mtcnn()
        self._mtcnn = mtcnn

    def detect_faces(self, image_bgr):
        """Retourne la liste des `Detection` (coordonnées dans l'image d'origine),
        du plus grand au plus petit visage."""
        height, width = image_bgr.shape[:2]
        scale = 1.0
        work = image_bgr
        longest = max(height, width)
        if self.max_side and longest > self.max_side:
            scale = self.max_side / longest
            work = cv2.resize(
                image_bgr, (int(round(width * scale)), int(round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )

        rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
        boxes, probs, points = self._mtcnn.detect(rgb, landmarks=True)
        if boxes is None:
            return []

        detections = []
        for box, prob, landmarks in zip(boxes, probs, points):
            if prob is None or float(prob) < self.score_threshold:
                continue
            x1, y1, x2, y2 = (np.asarray(box, dtype=np.float64) / scale).tolist()

            # Recadre la boîte dans l'image.
            x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
            x2, y2 = min(width, int(round(x2))), min(height, int(round(y2)))
            if x2 <= x1 or y2 <= y1:
                continue
            if x2 - x1 < self.min_face_size or y2 - y1 < self.min_face_size:
                continue
            marks = None
            if landmarks is not None:
                marks = (np.asarray(landmarks, dtype=np.float32).reshape(5, 2) / scale).astype(np.float32)
            detections.append(Detection((x1, y1, x2 - x1, y2 - y1), float(prob), marks))

        detections.sort(key=lambda d: d.box[2] * d.box[3], reverse=True)
        return detections

    def detect(self, image_bgr):
        """Contrat d'équipe : retourne seulement les boîtes (x, y, w, h)."""
        return [d.box for d in self.detect_faces(image_bgr)]
