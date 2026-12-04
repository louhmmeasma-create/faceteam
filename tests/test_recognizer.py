import numpy as np

from src import config
from src.recognition.recognizer import FaceRecognizer
from tests.helpers import make_people


def test_identifies_known_person():
    names, vectors = make_people(["asma", "hind", "hafsa"], seed=1)
    recognizer = FaceRecognizer(names, vectors, threshold=0.5)
    name, score = recognizer.identify(vectors[0])      # un vecteur d'Asma
    assert name == "asma"
    assert score > 0.9


def test_each_person_is_found():
    names, vectors = make_people(["asma", "hind", "hafsa", "safae"], seed=2)
    recognizer = FaceRecognizer(names, vectors, threshold=0.5)
    for expected, vector in zip(names, vectors):
        assert recognizer.identify(vector)[0] == expected


def test_unknown_face_is_rejected():
    names, vectors = make_people(["asma", "hind"], seed=3)
    recognizer = FaceRecognizer(names, vectors, threshold=0.6)
    stranger = make_people(["intruse"], seed=99, per_person=1)[1][0]
    name, score = recognizer.identify(stranger)
    assert name == config.UNKNOWN_LABEL
    assert score < 0.6


def test_threshold_controls_decision():
    names, vectors = make_people(["asma", "hind"], seed=4)
    query = vectors[0]
    assert FaceRecognizer(names, vectors, threshold=0.5).identify(query)[0] == "asma"
    assert FaceRecognizer(names, vectors, threshold=1.01).identify(query)[0] == config.UNKNOWN_LABEL


def test_empty_database_returns_unknown():
    recognizer = FaceRecognizer([], np.zeros((0, 8)))
    assert recognizer.identify(np.ones(8)) == (config.UNKNOWN_LABEL, 0.0)


def test_top_k_averages_best_photos():
    # Deux photos d'Asma : une identique à la requête, une opposée.
    query = np.array([1.0, 0.0])
    names = ["asma", "asma", "hind"]
    vectors = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]])
    top1 = FaceRecognizer(names, vectors, threshold=0.0, top_k=1).class_scores(query)
    top2 = FaceRecognizer(names, vectors, threshold=0.0, top_k=2).class_scores(query)
    assert np.isclose(top1["asma"], 1.0)
    assert np.isclose(top2["asma"], 0.0)
