"""Dessin des rectangles et des noms sur l'image (texte ASCII : cv2 ne gère pas les accents)."""
import unicodedata

import cv2

from src import config
from src.identities import display_name

GREEN = (0, 200, 0)
ORANGE = (0, 165, 255)
RED = (0, 0, 230)
WHITE = (255, 255, 255)


def ascii_text(text):
    """Retire les accents (cv2.putText les affiche en '?') : 'Hélène' -> 'Helene'."""
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")


def describe(result, debug=False, identities=None):
    """Retourne (texte, couleur) à afficher pour un `FaceResult`.

    `identities` : dictionnaire {identifiant: nom} lu dans data/identites.csv (facultatif).
    Sans lui, on affiche l'identifiant (ID_01).
    """
    if not result.known:
        text, color = f"{config.UNKNOWN_LABEL} ({result.score:.2f})", RED
    else:
        name = ascii_text(display_name(result.name, identities))
        status = result.liveness
        if status in ("disabled", "live"):
            text, color = f"{name} ({result.score:.2f})", GREEN
        elif status == "verifying":
            text, color = "Verification...", ORANGE
        elif status == "spoof":
            text, color = "Photo/ecran suspect", RED
        elif status == "blurry":
            text, color = f"{name} - image floue", ORANGE
        elif status == "collecting":
            text, color = f"{name} - verification...", ORANGE
        else:  # visage secondaire, non vérifié
            text, color = f"{name} ({result.score:.2f})", ORANGE
    if debug and result.motion is not None:
        text += f" m={result.motion:.3f}"
    return text, color


def annotate(frame, results, debug=False, identities=None):
    """Dessine chaque visage reconnu sur `frame` (modifié en place) et la retourne."""
    for result in results:
        x, y, w, h = result.box
        text, color = describe(result, debug, identities)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top = max(0, y - th - baseline - 6)
        cv2.rectangle(frame, (x, top), (x + tw + 8, top + th + baseline + 6), color, -1)
        cv2.putText(frame, text, (x + 4, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2, cv2.LINE_AA)
    return frame