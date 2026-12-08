"""Évaluation honnête du système sur les photos de test (jamais vues à l'entraînement).

Usage :
    python -m src.recognition.train           # d'abord, construire la base
    python -m src.evaluation.evaluate
    python -m src.evaluation.evaluate --threshold 0.45

Le recognizer est construit avec les photos "train" (inscription) uniquement, sous forme
d'un embedding moyen par identifiant ; on mesure ensuite ses décisions sur les photos
"test" (et sur data/raw/unknown/ s'il existe).

Vocabulaire :
    FAR = taux d'inconnus acceptés à tort (faux positifs, le plus grave en sécurité)
    FRR = taux de membres rejetés à tort (faux négatifs)
    EER = point où FAR = FRR
"""
import argparse
import time
from pathlib import Path

import numpy as np

from src import config
from src.evaluation.plots import plot_confusion_matrix, plot_far_frr, plot_roc
from src.recognition.recognizer import FaceRecognizer
from src.recognition.store import EmbeddingStore


# ----------------------------------------------------------------------------
# Fonctions de calcul (pures, testées dans tests/test_evaluate.py)
# ----------------------------------------------------------------------------
def confusion_matrix(true_labels, pred_labels, labels):
    """Matrice (lignes = vrai, colonnes = prédit) selon l'ordre de `labels`."""
    index = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for true, pred in zip(true_labels, pred_labels):
        matrix[index[true], index[pred]] += 1
    return matrix


def per_class_metrics(confusion, labels):
    """Précision, rappel, F1 et support de chaque classe : {label: dict}."""
    metrics = {}
    for i, label in enumerate(labels):
        tp = confusion[i, i]
        predicted = confusion[:, i].sum()
        actual = confusion[i, :].sum()
        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        metrics[label] = {"precision": float(precision), "recall": float(recall),
                          "f1": float(f1), "support": int(actual)}
    return metrics


def compute_far_frr(genuine, impostor, thresholds):
    """FAR et FRR pour chaque seuil.

    genuine  : scores de la bonne personne (devraient être au-dessus du seuil)
    impostor : meilleurs scores d'inconnus (devraient être sous le seuil)
    """
    genuine = np.asarray(genuine, dtype=float)
    impostor = np.asarray(impostor, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)
    nan = np.full(len(thresholds), np.nan)
    frr = (genuine[None, :] < thresholds[:, None]).mean(axis=1) if genuine.size else nan
    far = (impostor[None, :] >= thresholds[:, None]).mean(axis=1) if impostor.size else nan
    return far, frr


def find_eer(far, frr, thresholds):
    """Retourne (EER, seuil) ou (None, None) si indéfini."""
    gap = np.abs(np.asarray(far) - np.asarray(frr))
    if np.all(np.isnan(gap)):
        return None, None
    i = int(np.nanargmin(gap))
    return float((far[i] + frr[i]) / 2.0), float(thresholds[i])


def threshold_for_far(far, thresholds, target=0.01):
    """Plus petit seuil dont le FAR est <= target (donc le FRR le plus bas possible)."""
    far = np.asarray(far)
    if np.all(np.isnan(far)):
        return None
    ok = np.flatnonzero(far <= target)
    return float(thresholds[ok[0]]) if ok.size else None


# ----------------------------------------------------------------------------
# Évaluation complète
# ----------------------------------------------------------------------------
def evaluate(store, threshold=config.MATCH_THRESHOLD):
    train = store.subset(splits=("train",), include_unknown=False)
    test = store.subset(splits=("test",), include_unknown=True)
    if len(train) == 0 or len(test) == 0:
        raise ValueError("Il faut des photos 'train' (inscription) et 'test' : ajoute des photos "
                         f"dans data/raw/<ID>/{config.ENROLL_DIRNAME}/ et data/raw/<ID>/{config.TEST_DIRNAME}/.")

    recognizer = FaceRecognizer(train.names, train.embeddings, threshold=threshold)
    members = train.people()
    labels = members + [config.UNKNOWN_LABEL]

    true_labels, pred_labels = [], []
    genuine, impostor_unknown, impostor_members = [], [], []
    durations = []   # temps de reconnaissance de chaque photo, en secondes
    for name, embedding in zip(test.names, test.embeddings):
        scores = recognizer.class_scores(embedding)
        start = time.perf_counter()
        predicted, _ = recognizer.identify(embedding)
        durations.append(time.perf_counter() - start)
        if name == config.UNKNOWN_FOLDER:
            true_labels.append(config.UNKNOWN_LABEL)
            impostor_unknown.append(max(scores.values()))
        elif name in scores:
            true_labels.append(name)
            genuine.append(scores[name])
            others = [value for person, value in scores.items() if person != name]
            if others:
                impostor_members.append(max(others))
        else:
            continue   # personne absente de la base d'entraînement : ignorée
        pred_labels.append(predicted)

    confusion = confusion_matrix(true_labels, pred_labels, labels)
    impostors = impostor_unknown if impostor_unknown else impostor_members
    thresholds = np.linspace(0.0, 1.0, 201)
    far, frr = compute_far_frr(genuine, impostors, thresholds)
    eer, eer_threshold = find_eer(far, frr, thresholds)
    safe_threshold = threshold_for_far(far, thresholds, target=0.01)

    return {
        "labels": labels,
        "confusion": confusion,
        "accuracy": float(np.trace(confusion) / max(confusion.sum(), 1)),
        "per_class": per_class_metrics(confusion, labels),
        "n_test": int(confusion.sum()),
        "n_unknown_test": len(impostor_unknown),
        "impostor_source": "photos du dossier unknown" if impostor_unknown
                           else "autres membres (pas de dossier unknown)",
        "threshold": float(threshold),
        "mean_time_ms": float(np.mean(durations) * 1000) if durations else 0.0,
        "thresholds": thresholds, "far": far, "frr": frr,
        "eer": eer, "eer_threshold": eer_threshold, "safe_threshold": safe_threshold,
        "safe_threshold_frr": (float(frr[int(np.argmin(np.abs(thresholds - safe_threshold)))])
                               if safe_threshold is not None else None),
    }


def format_report(result):
    """Rapport texte lisible, à copier dans le rapport de projet."""
    labels = result["labels"]
    lines = [
        "=== Évaluation FaceTeam ===",
        f"Seuil de décision : {result['threshold']:.2f} (similarité cosinus avec l'embedding moyen)",
        f"Photos de test : {result['n_test']} (dont {result['n_unknown_test']} inconnus)",
        f"Précision globale : {result['accuracy']:.1%}",
        f"Temps moyen de reconnaissance : {result['mean_time_ms']:.3f} ms par visage",
        "",
        f"{'Classe':<12}{'Précision':>10}{'Rappel':>9}{'F1':>8}{'Support':>9}",
    ]
    for label in labels:
        m = result["per_class"][label]
        lines.append(f"{label:<12}{m['precision']:>10.2f}{m['recall']:>9.2f}{m['f1']:>8.2f}{m['support']:>9d}")

    lines += ["", "Matrice de confusion (lignes = réel, colonnes = prédit)"]
    lines.append(" " * 12 + "".join(f"{label[:8]:>9}" for label in labels))
    for i, label in enumerate(labels):
        lines.append(f"{label[:11]:<12}" + "".join(f"{v:>9d}" for v in result["confusion"][i]))

    lines += ["", f"Scores d'imposteurs calculés à partir de : {result['impostor_source']}"]
    if result["eer"] is None:
        lines.append("FAR/FRR : impossible à calculer (pas assez de données).")
    else:
        lines.append(f"EER ≈ {result['eer']:.1%} au seuil {result['eer_threshold']:.2f}")
        if result["safe_threshold"] is not None:
            lines.append(f"Seuil minimal pour FAR <= 1 % : {result['safe_threshold']:.2f} "
                         f"(FRR correspondant : {result['safe_threshold_frr']:.1%})")
        else:
            lines.append("Aucun seuil ne donne FAR <= 1 % sur ces données.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Évalue le système sur les photos de test.")
    parser.add_argument("--db", type=Path, default=config.DB_PATH)
    parser.add_argument("--threshold", type=float, default=config.MATCH_THRESHOLD)
    parser.add_argument("--out-dir", type=Path, default=config.FIGURES_DIR)
    args = parser.parse_args()

    store = EmbeddingStore.load_or_exit(args.db)
    try:
        result = evaluate(store, args.threshold)
    except ValueError as exc:
        raise SystemExit(str(exc))

    report = format_report(result)
    print(report)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "rapport_evaluation.txt").write_text(report, encoding="utf-8")
    plot_confusion_matrix(result["confusion"], result["labels"], args.out_dir / "confusion_matrix.png")
    plot_far_frr(result["thresholds"], result["far"], result["frr"], args.out_dir / "far_frr.png",
                 eer_threshold=result["eer_threshold"], operating_threshold=args.threshold)
    plot_roc(result["far"], result["frr"], args.out_dir / "roc.png")
    print(f"\nRapport et graphiques enregistrés dans : {args.out_dir}")


if __name__ == "__main__":
    main()