"""Capture automatique de tes photos avec la webcam.

Usage :
    python -m src.data_collection.capture_webcam --name asma
    python -m src.data_collection.capture_webcam --name asma --count 60 --interval 0.6

Déroulement : appuie sur ESPACE, puis suis les consignes affichées (angle,
expression, distance...). Une photo est prise automatiquement à intervalle
régulier. Les photos vont dans data/raw/<prenom>/ (ignoré par Git).
Touche q : quitter.

Rappel : ces photos sont des données biométriques. Chacune ne photographie que
elle-même (ou une personne qui a donné son accord) et ne les pousse jamais sur GitHub.
"""
import argparse
import math
import re
import time
from pathlib import Path

import cv2

from src import config
from src.utils import list_images, write_image

PROMPTS = [
    "Face, expression neutre",
    "Face, grand sourire",
    "Tourne un peu la tete a gauche",
    "Tourne un peu la tete a droite",
    "Leve legerement le menton",
    "Baisse legerement le menton",
    "Rapproche-toi de la camera",
    "Eloigne-toi un peu",
    "Change de lumiere ou de place",
    "Mets/enleve tes lunettes",
]
COUNTDOWN_SECONDS = 3


def sanitize_name(name):
    """Prénom en minuscules, lettres/chiffres/_/- uniquement (nom de dossier sûr)."""
    clean = re.sub(r"[^a-z0-9_-]", "", name.strip().lower())
    if not clean:
        raise SystemExit("Nom invalide : utilise des lettres sans accents (ex. asma).")
    return clean


def next_index(folder):
    taken = {p.name for p in list_images(folder)}
    index = len(taken) + 1
    while f"img_{index:03d}.jpg" in taken:
        index += 1
    return index


def put_text(image, text, y, color=(255, 255, 255), scale=0.7):
    cv2.putText(image, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description="Capture de photos pour le dataset.")
    parser.add_argument("--name", required=True, help="ton prénom, sans accents (ex. asma)")
    parser.add_argument("--count", type=int, default=50, help="nombre de photos (défaut 50)")
    parser.add_argument("--interval", type=float, default=0.5, help="secondes entre deux photos")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    args = parser.parse_args()

    name = sanitize_name(args.name)
    out_dir = args.raw_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la caméra {args.camera} (essaie --camera 1).")

    per_prompt = max(1, math.ceil(args.count / len(PROMPTS)))
    index = next_index(out_dir)
    saved = 0
    start_at = None
    last_save = 0.0
    print(f"Photos enregistrées dans : {out_dir}")
    print("Appuie sur ESPACE pour commencer, q pour quitter.")

    try:
        while saved < args.count:
            ok, frame = capture.read()
            if not ok:
                break
            display = cv2.flip(frame, 1)   # effet miroir pour l'aperçu seulement
            now = time.time()
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            if start_at is None:
                put_text(display, "ESPACE pour commencer  (q = quitter)", 30, (0, 255, 255))
                if key == ord(" "):
                    start_at = now + COUNTDOWN_SECONDS
            elif now < start_at:
                put_text(display, f"Debut dans {int(start_at - now) + 1} ...", 30, (0, 255, 255), 1.0)
            else:
                if now - last_save >= args.interval:
                    write_image(out_dir / f"img_{index:03d}.jpg", frame)   # photo non retournée
                    index += 1
                    saved += 1
                    last_save = now
                prompt = PROMPTS[min(saved // per_prompt, len(PROMPTS) - 1)]
                put_text(display, prompt, 30, (0, 255, 0), 0.8)
                put_text(display, f"{saved}/{args.count}", 62)

            cv2.imshow("Capture - ESPACE / q", display)
    finally:
        capture.release()
        cv2.destroyAllWindows()

    print(f"{saved} photos enregistrées pour {name} ({len(list_images(out_dir))} au total).")


if __name__ == "__main__":
    main()
