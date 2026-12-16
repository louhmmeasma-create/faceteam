"""Banc d'essai du détecteur : quel réglage de DETECTION_SCORE et MIN_FACE_SIZE ?

Usage :
    python -m src.detection.benchmark
    python -m src.detection.benchmark --dir data/detection_tests --annotate
    python -m src.detection.benchmark --out docs/detection_resultats.md

Organisation des photos (une situation par dossier, ignoré par Git) :
    data/detection_tests/normal/  faible_lumiere/  lunettes/  angle/  loin/  ...

Chaque photo est censée contenir UN seul visage. Le script mesure, pour chaque
situation et chaque réglage :
    - taux de détection : % de photos où au moins un visage est trouvé
    - doublons : % de photos où plus d'un visage est trouvé (faux visages probables)
Un dossier dont le nom commence par "groupe" contient plusieurs personnes :
on affiche alors le nombre moyen de visages trouvés.

Le détecteur est lancé une seule fois avec des seuils très bas, puis chaque réglage
est simulé en filtrant les résultats : c'est rapide et le calcul est le même.
"""
import argparse
from pathlib import Path

import cv2

from src import config
from src.detection.detector import FaceDetector
from src.utils import list_images, read_image, write_image

DEFAULT_SCORES = [0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99]   # MTCNN donne ~0.99 aux vrais visages
DEFAULT_MIN_SIZES = [20, 30, 40, 60, 80, 100]
FLOOR_SCORE = 0.3      # seuil plancher pour collecter toutes les détections
# Remarque : MTCNN ne trouve pas les visages de moins de MTCNN_MIN_FACE_SIZE (20 px) dans config.py.
GROUP_PREFIX = "groupe"


# ----------------------------------------------------------------------------
# Calculs (purs, testés dans tests/test_benchmark.py)
# ----------------------------------------------------------------------------
def count_faces(faces, score, min_size):
    """Nombre de visages (confiance, taille) qui passent le réglage."""
    return sum(1 for conf, size in faces if conf >= score and size >= min_size)


def summarize(images_faces, score, min_size):
    """Statistiques d'une situation pour un réglage.

    images_faces : liste (une entrée par photo) de listes [(confiance, taille), ...]
    taille = plus petit côté de la boîte, en pixels.
    """
    counts = [count_faces(faces, score, min_size) for faces in images_faces]
    n = len(counts)
    if n == 0:
        return {"photos": 0, "detection": 0.0, "doublons": 0.0, "moyenne": 0.0}
    return {
        "photos": n,
        "detection": sum(c >= 1 for c in counts) / n,
        "doublons": sum(c > 1 for c in counts) / n,
        "moyenne": sum(counts) / n,
    }


def best_face_stats(images_faces):
    """Confiance et taille du meilleur visage de chaque photo (photos sans visage ignorées)."""
    best = [max(faces) for faces in images_faces if faces]
    if not best:
        return None
    confs = [c for c, _ in best]
    sizes = [s for _, s in best]
    return {"conf_min": min(confs), "conf_moy": sum(confs) / len(confs),
            "taille_min": min(sizes), "taille_moy": sum(sizes) / len(sizes)}


# ----------------------------------------------------------------------------
# Affichage
# ----------------------------------------------------------------------------
def cell(stats, group):
    if group:
        return f"{stats['moyenne']:.1f} vis."
    text = f"{stats['detection']:.0%}"
    if stats["doublons"]:
        text += f" (+{stats['doublons']:.0%})"
    return text


def markdown_table(title, header, rows):
    lines = [f"### {title}", "", "| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def build_report(results, scores, min_sizes, current_score, current_size):
    """results : {situation: images_faces}. Retourne le rapport en Markdown."""
    parts = [
        "## Banc d'essai du détecteur (MTCNN)\n",
        f"Réglage actuel : `DETECTION_SCORE = {current_score}`, `MIN_FACE_SIZE = {current_size}`.\n",
        "Cellule = % de photos où le visage est détecté ; (+x %) = photos avec un visage "
        "en trop (faux visage probable) ; dossiers « groupe » = nombre moyen de visages.\n",
    ]

    rows = []
    for name, images in results.items():
        stats = best_face_stats(images)
        if stats is None:
            rows.append([name, len(images), "-", "-", "-", "-"])
        else:
            rows.append([name, len(images), f"{stats['conf_min']:.2f}", f"{stats['conf_moy']:.2f}",
                         f"{stats['taille_min']:.0f}", f"{stats['taille_moy']:.0f}"])
    parts.append(markdown_table(
        "Vue d'ensemble (meilleur visage de chaque photo)",
        ["Situation", "Photos", "Confiance min", "Confiance moy.", "Taille min (px)", "Taille moy. (px)"],
        rows))

    header = ["Situation"] + [f"score {s}" + (" *" if s == current_score else "") for s in scores]
    rows = [[name] + [cell(summarize(images, s, current_size), name.startswith(GROUP_PREFIX))
                      for s in scores] for name, images in results.items()]
    parts.append(markdown_table(f"Effet de DETECTION_SCORE (MIN_FACE_SIZE = {current_size})", header, rows))

    header = ["Situation"] + [f"min {m}px" + (" *" if m == current_size else "") for m in min_sizes]
    rows = [[name] + [cell(summarize(images, current_score, m), name.startswith(GROUP_PREFIX))
                      for m in min_sizes] for name, images in results.items()]
    parts.append(markdown_table(f"Effet de MIN_FACE_SIZE (DETECTION_SCORE = {current_score})", header, rows))
    parts.append("\\* = valeur actuelle dans `config.py`.\n")
    return "\n".join(parts)


# ----------------------------------------------------------------------------
# Programme
# ----------------------------------------------------------------------------
def collect(folder, detector, annotate_dir=None, score=None, min_size=None):
    """Détecte les visages de chaque photo : liste de [(confiance, taille), ...]."""
    images_faces = []
    for path in list_images(folder):
        image = read_image(path)
        if image is None:
            print(f"  image illisible : {path.name}")
            continue
        detections = detector.detect_faces(image)
        images_faces.append([(d.confidence, min(d.box[2], d.box[3])) for d in detections])
        if annotate_dir is not None:
            for d in detections:
                x, y, w, h = d.box
                kept = d.confidence >= score and min(w, h) >= min_size
                color = (0, 200, 0) if kept else (0, 0, 255)   # vert = gardé, rouge = rejeté
                cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
                cv2.putText(image, f"{d.confidence:.2f} {min(w, h)}px", (x, max(15, y - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
            write_image(Path(annotate_dir) / folder.name / path.name, image)
    return images_faces


def main():
    parser = argparse.ArgumentParser(description="Banc d'essai du détecteur de visages.")
    parser.add_argument("--dir", type=Path, default=config.DATA_DIR / "detection_tests")
    parser.add_argument("--scores", type=float, nargs="+", default=DEFAULT_SCORES)
    parser.add_argument("--min-sizes", type=int, nargs="+", default=DEFAULT_MIN_SIZES)
    parser.add_argument("--score", type=float, default=config.DETECTION_SCORE,
                        help="réglage de référence (défaut : config.py)")
    parser.add_argument("--min-size", type=int, default=config.MIN_FACE_SIZE,
                        help="réglage de référence (défaut : config.py)")
    parser.add_argument("--annotate", action="store_true",
                        help="enregistre les photos avec les boîtes dans <dir>/_annotees/")
    parser.add_argument("--out", type=Path, help="enregistre aussi le rapport Markdown (ex. docs/...)")
    args = parser.parse_args()

    if not args.dir.is_dir():
        raise SystemExit(f"Dossier introuvable : {args.dir}\n"
                         "Range tes photos de test dans <dossier>/<situation>/*.jpg")
    folders = sorted(p for p in args.dir.iterdir() if p.is_dir() and not p.name.startswith("_"))
    if not folders:
        raise SystemExit(f"Aucun sous-dossier de situation dans {args.dir}")

    scores = sorted(set(args.scores) | {args.score})
    min_sizes = sorted(set(args.min_sizes) | {args.min_size})
    floor = min(FLOOR_SCORE, min(scores))
    detector = FaceDetector(score_threshold=floor, min_face_size=0)
    annotate_dir = args.dir / "_annotees" if args.annotate else None

    results = {}
    for folder in folders:
        print(f"Analyse : {folder.name} ...")
        results[folder.name] = collect(folder, detector, annotate_dir, args.score, args.min_size)

    report = build_report(results, scores, min_sizes, args.score, args.min_size)
    print("\n" + report)
    if annotate_dir is not None:
        print(f"Photos annotées : {annotate_dir}  (vert = visage gardé, rouge = rejeté par le réglage)")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(f"Rapport enregistré : {args.out}")


if __name__ == "__main__":
    main()
