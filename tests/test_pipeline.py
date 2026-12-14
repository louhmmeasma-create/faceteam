"""Test d'intégration du pipeline avec de faux détecteur/embedder (sans modèles)."""
import numpy as np

from src import config
from src.antispoofing.liveness import LivenessChecker
from src.detection.detector import Detection
from src.detection.preprocess import ARCFACE_TEMPLATE_112
from src.pipeline import FacePipeline
from src.recognition.recognizer import FaceRecognizer
from tests.helpers import make_people


class FakeDetector:
    def __init__(self, detections):
        self.detections = detections

    def detect_faces(self, frame):
        return self.detections


class FakeEmbedder:
    """Retourne, pour chaque visage, l'embedding prévu à l'avance."""
    def __init__(self, vectors):
        self.vectors = list(vectors)

    def embed_batch(self, faces):
        assert all(face.shape == (config.FACE_SIZE, config.FACE_SIZE, 3) for face in faces)
        return np.stack(self.vectors[: len(faces)])


def detection(x, y, size):
    landmarks = ARCFACE_TEMPLATE_112 / 112.0 * size + [x, y]
    return Detection((x, y, size, size), 0.99, landmarks.astype(np.float32))


def frame():
    return np.random.default_rng(0).integers(0, 255, size=(480, 640, 3), dtype=np.uint8)


def test_two_faces_one_known_one_unknown_without_liveness():
    names, vectors = make_people(["asma", "hind"], seed=3)
    stranger = make_people(["intruse"], per_person=1, seed=50)[1][0]
    recognizer = FaceRecognizer(names, vectors, threshold=0.6)
    pipeline = FacePipeline(
        recognizer,
        detector=FakeDetector([detection(50, 50, 200), detection(400, 100, 120)]),
        embedder=FakeEmbedder([vectors[0], stranger]),
        liveness=None,
    )
    results = pipeline.process(frame())
    assert [r.name for r in results] == ["asma", config.UNKNOWN_LABEL]
    assert results[0].confirmed and not results[1].confirmed
    assert results[0].liveness == "disabled"


def test_liveness_applies_to_largest_face_only_and_gates_attendance():
    names, vectors = make_people(["asma", "hind"], seed=3)
    recognizer = FaceRecognizer(names, vectors, threshold=0.5)
    liveness = LivenessChecker(frames=3)
    pipeline = FacePipeline(
        recognizer,
        detector=FakeDetector([detection(50, 50, 200), detection(400, 100, 120)]),
        embedder=FakeEmbedder([vectors[0], vectors[len(vectors) - 1]]),
        liveness=liveness,
    )
    results = pipeline.process(frame())
    assert results[0].liveness == "collecting"     # visage principal : en cours de vérification
    assert results[1].liveness == "skipped"        # visage secondaire : non vérifié
    assert not results[0].confirmed                # pas de présence tant que non confirmé vivant


def test_no_face_returns_empty_and_resets_liveness():
    names, vectors = make_people(["asma"], seed=3)
    liveness = LivenessChecker(frames=3)
    liveness._history.append(np.zeros((5, 2)))
    pipeline = FacePipeline(FaceRecognizer(names, vectors), detector=FakeDetector([]),
                            embedder=FakeEmbedder([]), liveness=liveness)
    assert pipeline.process(frame()) == []
    assert len(liveness._history) == 0
