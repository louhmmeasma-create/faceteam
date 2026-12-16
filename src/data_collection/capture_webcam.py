"""Capture automatique de tes photos avec la webcam.

Usage :
    python -m src.data_collection.capture_webcam --id ID_01 --mode inscription
    python -m src.data_collection.capture_webcam --id ID_01 --mode test
    python -m src.data_collection.capture_webcam --id unknown --count 20   # personne extérieure consentante

Modes :
    inscription : 25 photos par défaut -> data/raw/<ID>/inscription/
    test        : 10 photos par défaut -> data/raw/<ID>/test/
                  À prendre à un AUTRE moment ou dans une AUTRE salle que l'inscription.

Déroulement : appuie sur ESPACE, puis suis les consignes affichées (angle,
expression, distance...). Une photo est prise automatiquement toutes les 1,5 s
(--interval). Les dossiers sont ignorés par Git.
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


def sanitize_id(value):
    """Identifiant en majuscules (ex. ID_01) : lettres/chiffres/_/- uniquement (nom de dossier sûr).

    "unknown" (personne extérieure) est conservé tel quel, en minuscules.
    """
    clean = re.sub(r"[^A-Z0-9_-]", "", value.strip().upper())
    if not clean:
        raise SystemExit("Identifiant invalide : utilise des lettres/chiffres sans accents (ex. ID_01).")
    if clean.lower() == config.UNKNOWN_FOLDER:
        return config.UNKNOWN_FOLDER
    return clean


def target_folder(raw_dir, person_id, mode):
    """Dossier où ranger les photos : data/raw/<ID>/<mode>/ (data/raw/unknown/ pour les inconnus)."""
    if person_id == config.UNKNOWN_FOLDER:
        return Path(raw_dir) / config.UNKNOWN_FOLDER
    return Path(raw_dir) / person_id / mode


def default_count(mode):
    """Nombre de photos par défaut : 25 en inscription, 10 en test."""
    return config.ENROLL_DEFAULT_COUNT if mode == config.ENROLL_DIRNAME else config.TEST_DEFAULT_COUNT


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
    parser.add_argument("--id", required=True, help="ton identifiant (ex. ID_01), ou 'unknown' pour une personne extérieure")
    parser.add_argument("--mode", choices=(config.ENROLL_DIRNAME, config.TEST_DIRNAME),
                        default=config.ENROLL_DIRNAME,
                        help="inscription (25 photos par défaut) ou test (10 photos par défaut)")
    parser.add_argument("--count", type=int, default=None,
                        help="nombre de photos (défaut : 25 en inscription, 10 en test)")
    parser.add_argument("--interval", type=float, default=config.CAPTURE_INTERVAL_S,
                        help="secondes entre deux photos (défaut 1,5)")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    args = parser.parse_args()

    person_id = sanitize_id(args.id)
    count = args.count if args.count is not None else default_count(args.mode)
    out_dir = target_folder(args.raw_dir, person_id, args.mode)
    out_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la caméra {args.camera} (essaie --camera 1).")

    per_prompt = max(1, math.ceil(count / len(PROMPTS)))
    index = next_index(out_dir)
    saved = 0
    start_at = None
    last_save = 0.0
    print(f"Photos enregistrées dans : {out_dir}")
    if person_id != config.UNKNOWN_FOLDER and args.mode == config.TEST_DIRNAME:
        print("Rappel : les photos de test doivent être prises à un autre moment ou dans une autre salle "
              "que l'inscription.")
    print("Appuie sur ESPACE pour commencer, q pour quitter.")

    try:
        while saved < count:
            ok, frame = capture.read()
            if not ok:
                break
            display = cv2.flip(frame, 1)   # effet miroir pour l'aperçu seulement
            now = time.time()
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            if start_at is None:
                put_text(display, f"{person_id} / {args.mode} : ESPACE pour commencer  (q = quitter)", 30, (0, 255, 255))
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
                put_text(display, f"{saved}/{count}", 62)

            cv2.imshow("Capture - ESPACE / q", display)
    finally:
        capture.release()
        cv2.destroyAllWindows()

    print(f"{saved} photos enregistrées pour {person_id} ({len(list_images(out_dir))} au total dans {out_dir.name}/).")


if __name__ == "__main__":
    main()