import numpy as np
import pytest

from src import config
from src.evaluation.evaluate import (
    compute_far_frr, confusion_matrix, evaluate, find_eer, format_report,
    per_class_metrics, threshold_for_far,
)
from src.recognition.store import EmbeddingStore
from tests.helpers import make_people


def test_confusion_matrix_and_metrics():
    labels = ["a", "b", config.UNKNOWN_LABEL]
    true = ["a", "a", "b", "b", config.UNKNOWN_LABEL]
    pred = ["a", "b", "b", "b", "a"]
    cm = confusion_matrix(true, pred, labels)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]
    metrics = per_class_metrics(cm, labels)
    assert metrics["a"]["precision"] == 0.5 and metrics["a"]["recall"] == 0.5
    assert np.isclose(metrics["b"]["precision"], 2 / 3) and metrics["b"]["recall"] == 1.0
    assert metrics[config.UNKNOWN_LABEL]["recall"] == 0.0     # aucun inconnu rejeté


def test_far_frr_monotonic_and_eer():
    genuine = [0.9, 0.8, 0.85, 0.7, 0.95]
    impostor = [0.1, 0.2, 0.3, 0.4, 0.75]
    thresholds = np.linspace(0, 1, 101)
    far, frr = compute_far_frr(genuine, impostor, thresholds)
    assert far[0] == 1.0 and far[-1] == 0.0                   # seuil 0 : tout accepté ; seuil 1 : rien
    assert frr[0] == 0.0 and frr[-1] == 1.0
    assert np.all(np.diff(far) <= 1e-12) and np.all(np.diff(frr) >= -1e-12)
    eer, eer_threshold = find_eer(far, frr, thresholds)
    assert 0.0 <= eer <= 0.25
    assert 0.4 <= eer_threshold <= 0.8


def test_threshold_for_far():
    far = np.array([1.0, 0.5, 0.0, 0.0])
    thresholds = np.array([0.0, 0.3, 0.6, 0.9])
    assert threshold_for_far(far, thresholds, target=0.01) == 0.6
    assert threshold_for_far(np.array([1.0, 0.9]), np.array([0.0, 1.0])) is None


def test_far_frr_without_impostors_is_nan_safe():
    thresholds = np.linspace(0, 1, 11)
    far, frr = compute_far_frr([0.9, 0.8], [], thresholds)
    assert np.all(np.isnan(far))
    assert find_eer(far, frr, thresholds) == (None, None)


def build_store(with_unknown):
    members = ["asma", "hind", "hafsa"]
    names, vectors = make_people(members, per_person=10, seed=10)
    splits = (["train"] * 8 + ["test"] * 2) * len(members)
    if with_unknown:
        stranger = make_people(["intruse"], per_person=5, seed=77)[1]
        names += [config.UNKNOWN_FOLDER] * 5
        vectors = np.vstack([vectors, stranger])
        splits += ["test"] * 5
    return EmbeddingStore(names, vectors, splits)


def test_full_evaluation_with_unknown_class():
    result = evaluate(build_store(True), threshold=0.5)
    assert result["n_test"] == 6 + 5
    assert result["n_unknown_test"] == 5
    assert result["accuracy"] > 0.9
    assert result["impostor_source"].startswith("photos du dossier unknown")
    assert "Précision globale" in format_report(result)


def test_full_evaluation_without_unknown_uses_other_members():
    result = evaluate(build_store(False), threshold=0.5)
    assert result["n_unknown_test"] == 0
    assert result["impostor_source"].startswith("autres membres")
    assert result["eer"] is not None


def test_evaluate_requires_a_test_split():
    names, vectors = make_people(["asma"], per_person=4, seed=1)
    store = EmbeddingStore(names, vectors, ["train"] * 4)
    with pytest.raises(ValueError):
        evaluate(store)


def test_mean_time_is_measured():
    result = evaluate(build_store(True), threshold=0.5)
    assert result["mean_time_ms"] >= 0
    assert "Temps moyen" in format_report(result)


def test_plot_roc_creates_image(tmp_path):
    from src.evaluation.plots import plot_roc
    far = np.array([1.0, 0.5, 0.0])
    frr = np.array([0.0, 0.2, 1.0])
    plot_roc(far, frr, tmp_path / "roc.png")
    assert (tmp_path / "roc.png").exists()
