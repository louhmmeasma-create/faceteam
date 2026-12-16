import numpy as np

from src import config
from src.recognition.recognizer import FaceRecognizer
from src.recognition.store import EmbeddingStore
from tests.helpers import make_people


def test_identifies_known_person():
    names, vectors = make_people(["ID_01", "ID_02", "ID_03"], seed=1)
    recognizer = FaceRecognizer(names, vectors, threshold=0.5)
    name, score = recognizer.identify(vectors[0])      # un vecteur de ID_01
    assert name == "ID_01"
    assert score > 0.7


def test_each_person_is_found():
    names, vectors = make_people(["ID_01", "ID_02", "ID_03", "ID_04"], seed=2)
    recognizer = FaceRecognizer(names, vectors, threshold=0.5)
    for expected, vector in zip(names, vectors):
        assert recognizer.identify(vector)[0] == expected


def test_unknown_face_is_rejected():
    names, vectors = make_people(["ID_01", "ID_02"], seed=3)
    recognizer = FaceRecognizer(names, vectors, threshold=0.6)
    stranger = make_people(["intruse"], seed=99, per_person=1)[1][0]
    name, score = recognizer.identify(stranger)
    assert name == config.UNKNOWN_LABEL
    assert score < 0.6


def test_threshold_controls_decision():
    names, vectors = make_people(["ID_01", "ID_02"], seed=4)
    query = vectors[0]
    assert FaceRecognizer(names, vectors, threshold=0.5).identify(query)[0] == "ID_01"
    assert FaceRecognizer(names, vectors, threshold=1.01).identify(query)[0] == config.UNKNOWN_LABEL


def test_empty_database_returns_unknown():
    recognizer = FaceRecognizer([], np.zeros((0, 8)))
    assert recognizer.identify(np.ones(8)) == (config.UNKNOWN_LABEL, 0.0)


def test_score_is_similarity_to_the_mean_embedding():
    # Deux photos d'inscription : (1, 0) et (0, 1). Leur moyenne pointe vers (1, 1).
    names = ["ID_01", "ID_01", "ID_02"]
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
    recognizer = FaceRecognizer(names, vectors, threshold=0.0)
    scores = recognizer.class_scores(np.array([1.0, 1.0]))
    assert np.isclose(scores["ID_01"], 1.0)      # identique au vecteur moyen
    assert np.isclose(scores["ID_02"], -1.0)     # opposé
    # Une seule photo (1, 0) aurait donné seulement 0,707 : la moyenne est plus stable.
    assert np.isclose(recognizer.class_scores(np.array([1.0, 0.0]))["ID_01"], 2 ** -0.5)


def test_from_store_averages_only_enrollment_photos():
    # La photo de test (0, 1) ne doit PAS entrer dans la moyenne de ID_01.
    store = EmbeddingStore(
        ["ID_01", "ID_01"], np.array([[1.0, 0.0], [0.0, 1.0]]), ["train", "test"]
    )
    recognizer = FaceRecognizer.from_store(store, threshold=0.0)
    assert np.isclose(recognizer.class_scores(np.array([1.0, 0.0]))["ID_01"], 1.0)