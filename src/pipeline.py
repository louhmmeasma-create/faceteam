"""Pipeline complet : image -> visages -> noms (assemble tous les modules).

    frame -> détection -> alignement -> [anti-spoofing] -> embedding -> reconnaissance

Les composants sont injectables : on peut tester le pipeline avec de faux
modules (voir tests/test_pipeline.py) sans télécharger les modèles.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from src import config
from src.detection.preprocess import preprocess_face
from src.utils import box_area

LIVENESS_DISABLED = "disabled"
LIVENESS_SKIPPED = "skipped"   # visage secondaire : pas analysé


@dataclass
class FaceResult:
    box: Tuple[int, int, int, int]
    name: str                      # prénom ou "Inconnu"
    score: float                   # similarité cosinus avec la meilleure personne
    liveness: str                  # disabled / skipped / collecting / live / spoof / blurry
    motion: Optional[float] = None

    @property
    def known(self):
        return self.name != config.UNKNOWN_LABEL

    @property
    def confirmed(self):
        """Identité acceptée pour la présence : visage vivant (ou anti-spoofing désactivé)."""
        return self.known and self.liveness in (LIVENESS_DISABLED, "live")


class FacePipeline:
    def __init__(self, recognizer, detector=None, embedder=None, liveness=None):
        if detector is None:
            from src.detection.detector import FaceDetector
            detector = FaceDetector()
        if embedder is None:
            from src.recognition.embedder import FaceEmbedder
            embedder = FaceEmbedder()
        self.recognizer = recognizer
        self.detector = detector
        self.embedder = embedder
        self.liveness = liveness

    def process(self, frame_bgr):
        """Analyse une image et retourne la liste des `FaceResult`."""
        detections = self.detector.detect_faces(frame_bgr)
        if not detections:
            if self.liveness is not None:
                self.liveness.reset()
            return []

        primary = max(detections, key=lambda d: box_area(d.box))
        faces = [preprocess_face(frame_bgr, d.box, d.landmarks) for d in detections]
        embeddings = self.embedder.embed_batch(faces)

        results = []
        for detection, embedding in zip(detections, embeddings):
            name, score = self.recognizer.identify(embedding)
            motion = None
            if self.liveness is None:
                status = LIVENESS_DISABLED
            elif detection is primary:
                outcome = self.liveness.check(frame_bgr, detection.box, detection.landmarks)
                status, motion = outcome.status, outcome.motion
            else:
                status = LIVENESS_SKIPPED
            results.append(FaceResult(detection.box, name, score, status, motion))
        return results
