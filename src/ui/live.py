"""Flux vidéo en direct : lit la caméra (ou un fichier vidéo), analyse, dessine, mesure.

`iter_live` est un générateur : l'interface Streamlit affiche chaque image reçue.
Le code ne dépend pas de Streamlit, donc il se teste avec une fausse caméra
(tests/test_live.py).
"""
import dataclasses
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np

from src import config
from src.ui.drawing import annotate

DISPLAY_MAX_WIDTH = 800      # largeur maximale de l'image affichée (pixels)
LATENCY_WINDOW = 20          # nombre d'analyses utilisées pour la moyenne du temps de calcul
MAX_READ_FAILURES = 30       # lectures ratées de suite avant d'abandonner la caméra
VERIFYING = "verifying"      # identité pas encore confirmée : on n'affiche aucun nom
CONFIRM_ANALYSES = 4         # analyses de suite avec le même nom avant de le montrer
CONFIRM_MARGIN = 0.03        # marge au-dessus du seuil de similarité exigée pour confirmer


@dataclass
class LiveFrame:
    image: np.ndarray                         # image annotée (BGR), prête à afficher
    results: List = field(default_factory=list)
    analyzed: bool = False                    # True si cette image vient d'être analysée
    latency_ms: float = 0.0                   # temps de calcul moyen d'une analyse (ms)
    new_arrivals: List = field(default_factory=list)


class IdentityConfirmer:
    """Confirmation stricte : un nom n'est montré, et la présence comptée, qu'après plusieurs analyses de suite.

    Une erreur isolée (un visage pris un instant pour quelqu'un d'autre) ne passe plus :
    tant que le même nom n'est pas revenu `needed` fois de suite avec un score
    d'au moins `threshold + margin`, le visage est marqué « verifying » et aucun nom n'apparaît.
    Les visages sont suivis d'une analyse à l'autre par la position de leur boîte.
    """

    def __init__(self, threshold=None, needed=CONFIRM_ANALYSES, margin=CONFIRM_MARGIN):
        self.threshold = float(config.MATCH_THRESHOLD if threshold is None else threshold)
        self.needed = max(1, int(needed))
        self.margin = float(margin)
        self._tracks = []           # un suivi par visage : centre, taille, nom, compteur

    def reset(self):
        self._tracks = []

    def _match(self, box, taken):
        x, y, w, h = box
        center = (x + w / 2.0, y + h / 2.0)
        best, best_dist = None, None
        for index, track in enumerate(self._tracks):
            if index in taken:
                continue
            dist = ((center[0] - track["center"][0]) ** 2 + (center[1] - track["center"][1]) ** 2) ** 0.5
            if dist <= 0.75 * max(w, h, track["size"]) and (best is None or dist < best_dist):
                best, best_dist = index, dist
        return best

    def update(self, results):
        """Retourne les résultats, avec `liveness = "verifying"` pour les identités non confirmées."""
        tracks, taken, output = [], set(), []
        for result in results:
            x, y, w, h = result.box
            index = self._match(result.box, taken)
            previous = self._tracks[index] if index is not None else None
            if index is not None:
                taken.add(index)
            strong = result.known and result.score >= self.threshold + self.margin
            if strong and previous is not None and previous["name"] == result.name:
                count = previous["count"] + 1
            else:
                count = 1 if strong else 0
            tracks.append({"center": (x + w / 2.0, y + h / 2.0), "size": max(w, h),
                           "name": result.name if strong else None, "count": count})
            sure = strong and count >= self.needed
            if result.known and not sure and result.liveness not in ("spoof", "blurry"):
                result = dataclasses.replace(result, liveness=VERIFYING)
            output.append(result)
        self._tracks = tracks
        return output


def open_capture(source):
    """Ouvre une caméra (numéro) ou un fichier vidéo (chemin). Retourne None en cas d'échec."""
    capture = cv2.VideoCapture(source)
    if not capture.isOpened() and isinstance(source, int) and sys.platform == "win32":
        capture.release()
        capture = cv2.VideoCapture(source, cv2.CAP_DSHOW)   # 2e essai : pilote DirectShow de Windows
    if not capture.isOpened():
        capture.release()
        return None
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)               # moins de retard (ignoré si non géré)
    return capture


def _shrink(image, max_width=DISPLAY_MAX_WIDTH):
    height, width = image.shape[:2]
    if width <= max_width:
        return image
    scale = max_width / float(width)
    return cv2.resize(image, (max_width, int(round(height * scale))), interpolation=cv2.INTER_AREA)


def iter_live(capture, pipeline, session, skip=2, identities=None, debug=False,
              max_frames=None, loop_video=False, confirmer=None):
    """Boucle principale : lit, analyse 1 image sur `skip`, met à jour la séance, annote.

    `capture` doit fournir read() et release() (comme cv2.VideoCapture).
    La caméra est toujours relâchée à la fin, même si l'interface interrompt la boucle.
    """
    skip = max(1, int(skip))
    latencies = deque(maxlen=LATENCY_WINDOW)
    results = []
    index = 0
    failures = 0
    try:
        while max_frames is None or index < max_frames:
            ok, frame = capture.read()
            if not ok or frame is None:
                failures += 1
                if failures > MAX_READ_FAILURES:
                    return                                  # caméra coupée ou vidéo terminée
                if loop_video:
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)  # fin de vidéo : on recommence
                time.sleep(0.01)
                continue
            failures = 0

            analyzed = index % skip == 0
            new_arrivals = []
            if analyzed:
                started = time.perf_counter()
                results = pipeline.process(frame)
                if confirmer is not None:
                    results = confirmer.update(results)
                latencies.append((time.perf_counter() - started) * 1000.0)
                new_arrivals = session.observe(results)
            index += 1

            annotate(frame, results, debug=debug, identities=identities)
            mean_ms = sum(latencies) / len(latencies) if latencies else 0.0
            yield LiveFrame(_shrink(frame), list(results), analyzed, mean_ms, new_arrivals)
    finally:
        capture.release()
