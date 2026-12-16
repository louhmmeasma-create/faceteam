"""Application temps réel : webcam -> noms affichés + journal de présence.

Usage :
    python -m src.ui.app
    python -m src.ui.app --no-liveness          # sans anti-spoofing
    python -m src.ui.app --debug                # affiche le score de mouvement (calibrage)
    python -m src.ui.app --skip 3               # analyse 1 image sur 3 (PC lent)

Touche q : quitter.
"""
import argparse
from pathlib import Path

import cv2

from src import config
from src.antispoofing.liveness import LivenessChecker
from src.pipeline import FacePipeline
from src.recognition.recognizer import FaceRecognizer
from src.identities import display_name, load_identities
from src.recognition.store import EmbeddingStore
from src.ui.attendance import AttendanceLog
from src.ui.drawing import GREEN, annotate, ascii_text

WINDOW_NAME = "FaceTeam - q pour quitter"


def main():
    parser = argparse.ArgumentParser(description="Reconnaissance faciale en temps réel.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--db", type=Path, default=config.DB_PATH)
    parser.add_argument("--threshold", type=float, default=config.MATCH_THRESHOLD)
    parser.add_argument("--skip", type=int, default=2, help="analyse 1 image sur N (défaut 2)")
    parser.add_argument("--no-liveness", action="store_true")
    parser.add_argument("--no-log", action="store_true", help="n'écrit pas le journal de présence")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    store = EmbeddingStore.load_or_exit(args.db)
    recognizer = FaceRecognizer.from_store(store, threshold=args.threshold)
    identities = load_identities()   # data/identites.csv (local) ; vide -> on affiche les identifiants
    print(f"Base chargée : {len(recognizer.names)} visages, personnes : {', '.join(store.people())}")

    liveness = None if args.no_liveness else LivenessChecker()
    pipeline = FacePipeline(recognizer, liveness=liveness)
    log = None if args.no_log else AttendanceLog()

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la caméra {args.camera} (essaie --camera 1).")

    frame_index = 0
    results = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            if frame_index % max(1, args.skip) == 0:
                results = pipeline.process(frame)
                if log is not None:
                    for result in results:
                        if result.confirmed and log.mark(result.name, result.score):
                            print(f"Présence enregistrée : {result.name}")
            frame_index += 1

            annotate(frame, results, debug=args.debug, identities=identities)
            if log is not None and log.today():
                present = ", ".join(ascii_text(display_name(name, identities)) for name in log.today())
                cv2.putText(frame, f"Presents : {present}", (10, 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2, cv2.LINE_AA)

            cv2.imshow(WINDOW_NAME, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()