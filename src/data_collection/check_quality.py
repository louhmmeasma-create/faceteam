"""Contrôle qualité des photos : un seul visage, net, assez grand.

Usage :
    python -m src.data_collection.check_quality
    python -m src.data_collection.check_quality --person ID_01
    python -m src.data_collection.check_quality --move-bad   # déplace les photos rejetées dans data/rejected/

Organisation contrôlée :
    data/raw/<ID>/inscription/   (20 à 25 photos attendues)
    data/raw/<ID>/test/          (5 à 10 photos attendues)
    data/raw/unknown/            (dossier simple, sans sous-dossiers)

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


def count_warnings(valid, total, minimum, maximum):
    """Avertissements si le nombre de photos est hors de la cible [minimum, maximum]."""
    warnings = []
    if valid < minimum:
        warnings.append(f"seulement {valid} photos valides (vise {minimum} à {maximum})")
    if total > maximum:
        warnings.append(f"{total} photos (vise {minimum} à {maximum} au maximum)")
    return warnings


def review_folder(label, files, detector, move_bad=False, rejected_dir=None, minimum=None, maximum=None):
    """Contrôle une liste de photos, affiche le résultat et retourne le nombre de photos rejetées."""
    bad = 0
    print(f"\n{label} : {len(files)} photos")
    for path in files:
        problems = check_image(path, detector)
        if not problems:
            continue
        bad += 1
        print(f"  [X] {path.name} : {'; '.join(problems)}")
        if move_bad and rejected_dir is not None:
            rejected_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(rejected_dir / path.name))
    print(f"  -> {len(files) - bad} OK, {bad} à refaire/supprimer")
    if minimum is not None and maximum is not None:
        for warning in count_warnings(len(files) - bad, len(files), minimum, maximum):
            print(f"  Attention : {warning}.")
    return bad


def main():
    parser = argparse.ArgumentParser(description="Contrôle qualité du dataset.")
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    parser.add_argument("--person", help="ne contrôler qu'un dossier (ex. ID_01)")
    parser.add_argument("--move-bad", action="store_true",
                        help="déplace les photos rejetées dans data/rejected/<ID>/<inscription ou test>/")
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
        rejected = config.DATA_DIR / "rejected" / folder.name
        if folder.name.lower() == config.UNKNOWN_FOLDER:
            review_folder(folder.name, list_images(folder), detector, args.move_bad, rejected)
            continue
        for sub, minimum, maximum in ((config.ENROLL_DIRNAME, config.ENROLL_MIN, config.ENROLL_MAX),
                                      (config.TEST_DIRNAME, config.TEST_MIN, config.TEST_MAX)):
            review_folder(f"{folder.name}/{sub}", list_images(folder / sub), detector,
                          args.move_bad, rejected / sub, minimum, maximum)


if __name__ == "__main__":
    main()