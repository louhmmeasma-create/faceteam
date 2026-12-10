"""Anti-spoofing par différence entre images successives (cahier des charges).

Contrat d'équipe :
    LivenessChecker().is_live(frame, box, landmarks) -> bool

Principe : on garde les `frames` (3) dernières images de la zone du visage
(recadrée sur la boîte, taille fixe, niveaux de gris, légèrement floutée) et on
calcule la différence moyenne de pixels entre images successives.

La boîte du détecteur bouge de quelques pixels d'une image à l'autre, même sur
une photo immobile. Pour ne pas prendre ce décalage pour de la vie, on compare
deux images après avoir compensé le meilleur décalage (+/- LIVENESS_MAX_SHIFT pixels) :

    - différence sous le seuil  -> seul un décalage rigide : photo posée -> SPOOF
    - différence au-dessus      -> le visage change vraiment (clignement,
                                   expression, bouche) : personne réelle -> LIVE

LIMITES (à écrire dans le rapport) : une photo ou un écran que l'on agite, ou
une vidéo rejouée, produit aussi des différences et peut tromper la méthode.
Le seuil `LIVENESS_MIN_DIFF` doit être calibré avec `python -m src.ui.app --debug`
(la valeur affichée `m=` est la différence moyenne après compensation).
"""
from collections import deque
from dataclasses import dataclass

import cv2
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
    motion: float = 0.0      # différence moyenne de pixels entre images successives
    sharpness: float = 0.0

    @property
    def live(self):
        return self.status == LIVE


class LivenessChecker:
    def __init__(self, frames=config.LIVENESS_FRAMES, min_diff=config.LIVENESS_MIN_DIFF,
                 patch_size=config.LIVENESS_PATCH_SIZE, min_sharpness=config.LIVENESS_MIN_SHARPNESS,
                 max_shift=config.LIVENESS_MAX_SHIFT, blur_kernel=config.LIVENESS_BLUR_KERNEL):
        self.frames = max(2, int(frames))
        self.min_diff = float(min_diff)
        self.patch_size = int(patch_size)
        self.min_sharpness = float(min_sharpness)
        self.max_shift = max(0, int(max_shift))
        self.blur_kernel = max(1, int(blur_kernel)) | 1   # impair
        self._history = deque(maxlen=self.frames)
        self._last_center = None

    def reset(self):
        """Oublie l'historique (à appeler quand le visage suivi change ou disparaît)."""
        self._history.clear()
        self._last_center = None

    @staticmethod
    def sharpness(frame_bgr, box):
        """Netteté du visage : variance du Laplacien (basse = image floue)."""
        return face_sharpness(frame_bgr, box)

    def _patch(self, frame_bgr, box):
        """Zone du visage : recadrée sur la boîte, taille fixe, gris, floutée.

        Taille = patch_size + 2 * max_shift : la zone centrale (patch_size) est
        comparée à des zones décalées de l'image suivante.
        """
        x, y, w, h = (int(v) for v in box)
        crop = frame_bgr[max(0, y):max(0, y + h), max(0, x):max(0, x + w)]
        if crop.size == 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        side = self.patch_size + 2 * self.max_shift
        gray = cv2.resize(gray, (side, side), interpolation=cv2.INTER_AREA)
        if self.blur_kernel > 1:
            gray = cv2.GaussianBlur(gray, (self.blur_kernel, self.blur_kernel), 0)
        return gray.astype(np.float32)

    def _aligned_diff(self, previous, current):
        """Différence moyenne minimale entre `previous` (centre) et `current` décalée."""
        p, s = self.patch_size, self.max_shift
        center = previous[s:s + p, s:s + p]
        center = center - center.mean()   # un changement de luminosité global ne compte pas
        best = None
        for dy in range(2 * s + 1):
            for dx in range(2 * s + 1):
                cand = current[dy:dy + p, dx:dx + p]
                value = float(np.abs(center - (cand - cand.mean())).mean())
                if best is None or value < best:
                    best = value
        return best

    def check(self, frame_bgr, box, landmarks=None):
        """Analyse une image de plus et retourne un `LivenessResult`.

        `landmarks` n'est plus utilisé : il est gardé pour respecter le contrat d'équipe.
        """
        x, y, w, h = box
        center = np.array([x + w / 2.0, y + h / 2.0])
        if self._last_center is not None and np.linalg.norm(center - self._last_center) > 0.75 * max(w, h):
            self.reset()   # le visage suivi a sauté ailleurs : nouvelle personne
        self._last_center = center

        sharp = self.sharpness(frame_bgr, box)
        if sharp < self.min_sharpness:
            return LivenessResult(BLURRY, 0.0, sharp)

        patch = self._patch(frame_bgr, box)
        if patch is None:
            return LivenessResult(COLLECTING, 0.0, sharp)
        self._history.append(patch)
        if len(self._history) < self.frames:
            return LivenessResult(COLLECTING, 0.0, sharp)

        images = list(self._history)
        diffs = [self._aligned_diff(a, b) for a, b in zip(images[:-1], images[1:])]
        diff = float(np.mean(diffs))                  # différence moyenne de pixels
        status = LIVE if diff >= self.min_diff else SPOOF
        return LivenessResult(status, diff, sharp)

    def is_live(self, frame_bgr, box, landmarks=None):
        """Contrat d'équipe : True seulement si le visage est confirmé vivant."""
        return self.check(frame_bgr, box, landmarks).live
