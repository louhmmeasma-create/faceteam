"""Reconnaissance sur une photo (utile pour tester sans webcam, ex. photo de groupe).

Usage :
    python -m src.ui.predict_image photo.jpg
    python -m src.ui.predict_image photo.jpg --out resultat.jpg --threshold 0.45
"""
import argparse
from pathlib import Path

from src import config
from src.pipeline import FacePipeline
from src.recognition.recognizer import FaceRecognizer
from src.recognition.store import EmbeddingStore
from src.ui.drawing import annotate
from src.utils import read_image, write_image


def main():
    parser = argparse.ArgumentParser(description="Reconnaissance faciale sur une image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, default=Path("resultat.jpg"))
    parser.add_argument("--db", type=Path, default=config.DB_PATH)
    parser.add_argument("--threshold", type=float, default=config.MATCH_THRESHOLD)
    args = parser.parse_args()

    image = read_image(args.image)
    if image is None:
        raise SystemExit(f"Image illisible : {args.image}")
    store = EmbeddingStore.load_or_exit(args.db)
    recognizer = FaceRecognizer.from_store(store, threshold=args.threshold)
    pipeline = FacePipeline(recognizer, liveness=None)

    results = pipeline.process(image)
    if not results:
        print("Aucun visage détecté.")
    for result in results:
        print(f"{result.name:<10} score={result.score:.3f}  boîte={result.box}")

    annotate(image, results)
    write_image(args.out, image)
    print(f"Image annotée : {args.out}")


if __name__ == "__main__":
    main()
