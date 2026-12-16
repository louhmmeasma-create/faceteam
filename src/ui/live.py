"""Flux vidéo en direct : lit la caméra (ou un fichier vidéo), analyse, dessine, mesure.

`iter_live` est un générateur : l'interface Streamlit affiche chaque image reçue.
Le code ne dépend pas de Streamlit, donc il se teste avec une fausse caméra
(tests/test_live.py).
"""
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np

from src.ui.drawing import annotate

DISPLAY_MAX_WIDTH = 800      # largeur maximale de l'image affichée (pixels)
LATENCY_WINDOW = 20          # nombre d'analyses utilisées pour la moyenne du temps de calcul
MAX_READ_FAILURES = 30       # lectures ratées de suite avant d'abandonner la caméra


@dataclass
class LiveFrame:
    image: np.ndarray                         # image annotée (BGR), prête à afficher
    results: List = field(default_factory=list)
    analyzed: bool = False                    # True si cette image vient d'être analysée
    latency_ms: float = 0.0                   # temps de calcul moyen d'une analyse (ms)
    new_arrivals: List = field(default_factory=list)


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
              max_frames=None, loop_video=False):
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
                latencies.append((time.perf_counter() - started) * 1000.0)
                new_arrivals = session.observe(results)
            index += 1

            annotate(frame, results, debug=debug, identities=identities)
            mean_ms = sum(latencies) / len(latencies) if latencies else 0.0
            yield LiveFrame(_shrink(frame), list(results), analyzed, mean_ms, new_arrivals)
    finally:
        capture.release()
