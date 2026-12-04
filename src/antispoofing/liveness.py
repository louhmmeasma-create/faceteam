"""Anti-spoofing basique : un vrai visage bouge de façon "non rigide".

Contrat d'équipe :
    LivenessChecker().is_live(frame, box, landmarks) -> bool

Principe : on suit pendant `window` images la position des 5 points du visage
(yeux, nez, bouche) *relativement à la boîte du visage*. Sur un vrai visage,
clignements, sourires et petites rotations déforment ces points. Une photo
imprimée ou affichée sur un écran se déplace d'un bloc : la forme reste la même.

LIMITES (à écrire dans le rapport) : c'est une heuristique simple. Elle bloque
une photo tenue immobile ; une personne qui agite une photo ou une vidéo rejouée
peut la tromper. Le seuil doit être calibré avec `python -m src.ui.app --debug`.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from src import config
from src.utils import face_sharpness

COLLECTING = "collecting"   # pas encore assez d'images pour décider
LIVE = "live"
SPOOF = "spoof"
BLURRY = "blurry"


@dataclass(frozen=True)
class LivenessResult:
    status: str
    motion: float = 0.0
    sharpness: float = 0.0

    @property
    def live(self):
        return self.status == LIVE


class LivenessChecker:
    def __init__(self, window=config.LIVENESS_WINDOW, min_motion=config.LIVENESS_MIN_MOTION,
                 min_sharpness=config.LIVENESS_MIN_SHARPNESS):
        self.window = int(window)
        self.min_motion = float(min_motion)
        self.min_sharpness = float(min_sharpness)
        self._history = deque(maxlen=self.window)
        self._last_center = None

    def reset(self):
        """Oublie l'historique (à appeler quand le visage suivi change ou disparaît)."""
        self._history.clear()
        self._last_center = None

    @staticmethod
    def sharpness(frame_bgr, box):
        """Netteté du visage : variance du Laplacien (basse = image floue)."""
        return face_sharpness(frame_bgr, box)

    def check(self, frame_bgr, box, landmarks=None):
        """Analyse une image de plus et retourne un `LivenessResult`."""
        x, y, w, h = box
        center = np.array([x + w / 2.0, y + h / 2.0])
        if self._last_center is not None and np.linalg.norm(center - self._last_center) > 0.75 * max(w, h):
            self.reset()   # le visage suivi a sauté ailleurs : nouvelle personne
        self._last_center = center

        sharp = self.sharpness(frame_bgr, box)
        if sharp < self.min_sharpness:
            return LivenessResult(BLURRY, 0.0, sharp)
        if landmarks is None:
            return LivenessResult(COLLECTING, 0.0, sharp)

        # Points exprimés dans le repère de la boîte (indépendants du déplacement global).
        normalized = (np.asarray(landmarks, dtype=np.float32) - [x, y]) / [max(w, 1), max(h, 1)]
        self._history.append(normalized)
        if len(self._history) < self.window:
            return LivenessResult(COLLECTING, 0.0, sharp)

        stack = np.stack(self._history)                          # (T, 5, 2)
        stack = stack - stack.mean(axis=1, keepdims=True)        # on retire le décalage commun
        motion = float(stack.std(axis=0).mean())                 # variation de forme dans le temps
        status = LIVE if motion >= self.min_motion else SPOOF
        return LivenessResult(status, motion, sharp)

    def is_live(self, frame_bgr, box, landmarks=None):
        """Contrat d'équipe : True seulement si le visage est confirmé vivant."""
        return self.check(frame_bgr, box, landmarks).live
