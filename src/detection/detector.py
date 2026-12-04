"""Détection de visages avec YuNet (OpenCV).

Contrat d'équipe :
    FaceDetector().detect(image_bgr) -> list[(x, y, w, h)]
    FaceDetector().detect_faces(image_bgr) -> list[Detection]  (avec landmarks)
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from src import config, models


@dataclass
class Detection:
    """Un visage détecté.

    landmarks : tableau (5, 2) dans l'ordre
        0 = œil à gauche de l'image, 1 = œil à droite de l'image, 2 = nez,
        3 = coin de bouche à gauche de l'image, 4 = coin de bouche à droite.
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
        nms_threshold=0.3,
        top_k=5000,
        model_path=None,
    ):
        self.min_face_size = min_face_size
        self.max_side = max_side
        path = Path(model_path) if model_path else models.ensure_model(config.YUNET_FILE)
        self._detector = cv2.FaceDetectorYN.create(
            str(path), "", (320, 320), score_threshold, nms_threshold, top_k
        )

    def detect_faces(self, image_bgr):
        """Retourne la liste des `Detection` (coordonnées dans l'image d'origine)."""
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

        self._detector.setInputSize((work.shape[1], work.shape[0]))
        _, faces = self._detector.detect(work)
        if faces is None:
            return []

        detections = []
        for row in faces:
            x, y, w, h = (row[:4] / scale).tolist()
            landmarks = (row[4:14].reshape(5, 2) / scale).astype(np.float32)
            confidence = float(row[14])

            # Recadre la boîte dans l'image.
            x1, y1 = max(0, int(round(x))), max(0, int(round(y)))
            x2, y2 = min(width, int(round(x + w))), min(height, int(round(y + h)))
            if x2 - x1 < self.min_face_size or y2 - y1 < self.min_face_size:
                continue
            detections.append(Detection((x1, y1, x2 - x1, y2 - y1), confidence, landmarks))

        detections.sort(key=lambda d: d.box[2] * d.box[3], reverse=True)
        return detections

    def detect(self, image_bgr):
        """Contrat d'équipe : retourne seulement les boîtes (x, y, w, h)."""
        return [d.box for d in self.detect_faces(image_bgr)]
