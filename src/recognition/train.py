"""Construction de la base d'embeddings à partir des photos de data/raw/.

Usage :
    python -m src.recognition.train
    python -m src.recognition.train --encrypt        # base chiffrée (clé dans secret.key)

Pour chaque photo : détection -> alignement -> embedding.
Chaque personne a ~20 % de ses photos mises de côté (split "test") pour l'évaluation.
Le dossier data/raw/unknown/ (personnes extérieures) sert uniquement de test négatif.
"""
import argparse
from pathlib import Path

from src import config, security
from src.detection.detector import FaceDetector
from src.detection.preprocess import preprocess_face
from src.recognition.embedder import FaceEmbedder
from src.recognition.store import EmbeddingStore
from src.utils import box_area, list_images, read_image, split_files, write_image

import numpy as np


def build_store(raw_dir, detector, embedder, test_ratio=config.TEST_RATIO,
                seed=config.SPLIT_SEED, processed_dir=None, verbose=True):
    """Retourne (EmbeddingStore, statistiques par personne)."""
    names, vectors, splits = [], [], []
    stats = {}

    person_dirs = sorted(p for p in Path(raw_dir).iterdir() if p.is_dir())
    for person_dir in person_dirs:
        person = person_dir.name.lower()
        files = list_images(person_dir)
        if person == config.UNKNOWN_FOLDER:
            groups = (("train", []), ("test", files))   # les inconnus ne servent qu'à tester
        else:
            train_files, test_files = split_files(files, test_ratio, seed)
            groups = (("train", train_files), ("test", test_files))

        counters = {"trouvées": len(files), "utilisées": 0, "sans visage": 0, "illisibles": 0}
        for split, group in groups:
            faces = []
            for path in group:
                image = read_image(path)
                if image is None:
                    counters["illisibles"] += 1
                    continue
                detections = detector.detect_faces(image)
                if not detections:
                    counters["sans visage"] += 1
                    continue
                best = max(detections, key=lambda d: box_area(d.box))
                face = preprocess_face(image, best.box, best.landmarks)
                faces.append(face)
                if processed_dir is not None:
                    write_image(Path(processed_dir) / person / (path.stem + ".jpg"), face)
            if faces:
                embeddings = embedder.embed_batch(faces)
                vectors.append(embeddings)
                names.extend([person] * len(faces))
                splits.extend([split] * len(faces))
                counters["utilisées"] += len(faces)
        stats[person] = counters
        if verbose:
            print(f"  {person:<10} {counters}")

    embeddings = np.vstack(vectors) if vectors else np.zeros((0, config.EMBEDDING_DIM), dtype=np.float32)
    return EmbeddingStore(names, embeddings, splits), stats


def main():
    parser = argparse.ArgumentParser(description="Construit la base d'embeddings de l'équipe.")
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    parser.add_argument("--out", type=Path, default=config.DB_PATH)
    parser.add_argument("--test-ratio", type=float, default=config.TEST_RATIO)
    parser.add_argument("--encrypt", action="store_true", help="chiffre la base avec secret.key")
    parser.add_argument("--no-save-processed", action="store_true",
                        help="ne sauvegarde pas les visages recadrés dans data/processed/")
    args = parser.parse_args()

    if not args.raw_dir.is_dir():
        raise SystemExit(f"Dossier introuvable : {args.raw_dir}\n"
                         "Crée data/raw/<prenom>/ et ajoute-y tes photos "
                         "(python -m src.data_collection.capture_webcam --name <prenom>).")

    print("Chargement des modèles ...")
    detector = FaceDetector()
    embedder = FaceEmbedder()

    print(f"Analyse des photos de {args.raw_dir} :")
    processed_dir = None if args.no_save_processed else config.PROCESSED_DIR
    store, stats = build_store(args.raw_dir, detector, embedder, args.test_ratio,
                               processed_dir=processed_dir)

    if len(store) == 0:
        raise SystemExit("Aucun visage exploitable trouvé : vérifie tes photos.")

    missing = [m for m in config.TEAM if m not in stats]
    if missing:
        print(f"\nAttention : pas de dossier de photos pour : {', '.join(missing)}")
    for person, counters in stats.items():
        if person != config.UNKNOWN_FOLDER and counters["utilisées"] < 10:
            print(f"Attention : seulement {counters['utilisées']} photos utilisables pour {person} "
                  "(vise 30 à 50).")

    key = None
    if args.encrypt:
        key = security.load_key() or security.generate_key()
        print(f"Base chiffrée (clé : {config.SECRET_KEY_PATH.name}, à partager en privé, pas sur Git).")
    store.save(args.out, key=key)
    print(f"\nBase sauvegardée : {args.out}  ({len(store)} visages, {len(store.people())} personnes)")


if __name__ == "__main__":
    main()
