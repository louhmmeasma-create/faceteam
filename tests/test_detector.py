"""Test du décodage des sorties de YuNet (sans le modèle : on injecte un faux moteur)."""
import numpy as np

from src.detection.detector import FaceDetector


class FakeYuNet:
    def __init__(self, rows):
        self.rows = rows
        self.input_size = None

    def setInputSize(self, size):
        self.input_size = size

    def detect(self, image):
        if self.rows is None:
            return 0, None
        return 1, np.array(self.rows, dtype=np.float32)


def make_row(x, y, w, h, score=0.95):
    """Ligne YuNet : x, y, w, h, 5 points (x, y), score."""
    points = [x + 0.3 * w, y + 0.35 * h, x + 0.7 * w, y + 0.35 * h, x + 0.5 * w, y + 0.55 * h,
              x + 0.35 * w, y + 0.8 * h, x + 0.65 * w, y + 0.8 * h]
    return [x, y, w, h, *points, score]


def make_detector(rows, min_face_size=60, max_side=960):
    detector = FaceDetector.__new__(FaceDetector)   # on évite de charger le vrai modèle
    detector.min_face_size = min_face_size
    detector.max_side = max_side
    detector._detector = FakeYuNet(rows)
    return detector


def test_no_face_returns_empty_list():
    assert make_detector(None).detect_faces(np.zeros((480, 640, 3), np.uint8)) == []


def test_parses_boxes_landmarks_and_sorts_by_size():
    rows = [make_row(400, 100, 80, 80), make_row(100, 100, 200, 200)]
    detections = make_detector(rows).detect_faces(np.zeros((480, 640, 3), np.uint8))
    assert [d.box for d in detections] == [(100, 100, 200, 200), (400, 100, 80, 80)]
    assert detections[0].landmarks.shape == (5, 2)
    assert detections[0].confidence > 0.9


def test_small_faces_are_filtered_out():
    rows = [make_row(100, 100, 40, 40), make_row(300, 100, 100, 100)]
    detections = make_detector(rows, min_face_size=60).detect_faces(np.zeros((480, 640, 3), np.uint8))
    assert len(detections) == 1 and detections[0].box[2] == 100


def test_box_is_clipped_to_image():
    rows = [make_row(-20, 400, 120, 120)]                      # dépasse à gauche et en bas
    (detection,) = make_detector(rows).detect_faces(np.zeros((480, 640, 3), np.uint8))
    x, y, w, h = detection.box
    assert x == 0 and y == 400 and x + w <= 640 and y + h <= 480


def test_large_images_are_downscaled_and_boxes_scaled_back():
    big = np.zeros((1920, 2560, 3), np.uint8)                   # 2560 px -> réduit à 960
    scale = 960 / 2560
    rows = [make_row(500 * scale, 400 * scale, 600 * scale, 600 * scale)]
    detector = make_detector(rows, max_side=960)
    (detection,) = detector.detect_faces(big)
    assert detector._detector.input_size == (960, 720)
    x, y, w, h = detection.box
    assert abs(x - 500) <= 2 and abs(y - 400) <= 2 and abs(w - 600) <= 2


def test_detect_contract_returns_plain_boxes():
    boxes = make_detector([make_row(100, 100, 200, 200)]).detect(np.zeros((480, 640, 3), np.uint8))
    assert boxes == [(100, 100, 200, 200)]
