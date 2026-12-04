"""Contrôle qualité des photos : un seul visage, net, assez grand.

Usage :
    python -m src.data_collection.check_quality
    python -m src.data_collection.check_quality --person asma
    python -m src.data_collection.check_quality --move-bad   # déplace les photos rejetées dans data/rejected/

Pourquoi : une photo floue, sans visage ou avec deux personnes pollue la base
d'embeddings et fait baisser la précision de tout le monde.
"""
import argparse
import shutil
from pathlib import Path

from src import config
from src.detection.detector import FaceDetector
from src.utils import face_sharpness, list_images, read_image


def check_image(path, detector):
    """Retourne la liste des problèmes détectés sur une photo (vide = photo OK)."""
    image = read_image(path)
    if image is None:
        return ["image illisible"]

    problems = []
    height, width = image.shape[:2]
    if min(height, width) < config.QUALITY_MIN_IMAGE_SIDE:
        problems.append(f"image trop petite ({width}x{height})")

    detections = detector.detect_faces(image)
    if not detections:
        problems.append("aucun visage détecté")
        return problems
    if len(detections) > 1:
        problems.append(f"{len(detections)} visages détectés (un seul attendu)")

    sharpness = face_sharpness(image, detections[0].box)
    if sharpness < config.QUALITY_MIN_SHARPNESS:
        problems.append(f"visage flou (netteté {sharpness:.0f})")
    return problems


def main():
    parser = argparse.ArgumentParser(description="Contrôle qualité du dataset.")
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    parser.add_argument("--person", help="ne contrôler qu'un dossier (ex. asma)")
    parser.add_argument("--move-bad", action="store_true",
                        help="déplace les photos rejetées dans data/rejected/<prenom>/")
    args = parser.parse_args()

    if not args.raw_dir.is_dir():
        raise SystemExit(f"Dossier introuvable : {args.raw_dir}")

    detector = FaceDetector()
    folders = sorted(p for p in args.raw_dir.iterdir() if p.is_dir())
    if args.person:
        folders = [p for p in folders if p.name.lower() == args.person.lower()]
        if not folders:
            raise SystemExit(f"Aucun dossier '{args.person}' dans {args.raw_dir}")

    for folder in folders:
        files = list_images(folder)
        bad = 0
        print(f"\n{folder.name} : {len(files)} photos")
        for path in files:
            problems = check_image(path, detector)
            if not problems:
                continue
            bad += 1
            print(f"  [X] {path.name} : {'; '.join(problems)}")
            if args.move_bad:
                target = config.DATA_DIR / "rejected" / folder.name
                target.mkdir(parents=True, exist_ok=True)
                shutil.move(str(path), str(target / path.name))
        print(f"  -> {len(files) - bad} OK, {bad} à refaire/supprimer")
        if folder.name.lower() != config.UNKNOWN_FOLDER and len(files) - bad < 20:
            print("  Attention : moins de 20 photos valides, vise 30 à 50.")


if __name__ == "__main__":
    main()
