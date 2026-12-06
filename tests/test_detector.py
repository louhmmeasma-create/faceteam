"""Test du décodage des sorties de MTCNN (sans le modèle : on injecte un faux MTCNN)."""
import numpy as np

from src.detection.detector import FaceDetector


class FakeMTCNN:
    """Imite MTCNN.detect(img, landmarks=True) -> (boîtes x1,y1,x2,y2 ; probabilités ; points)."""
    def __init__(self, faces):
        self.faces = faces
        self.last_image = None

    def detect(self, image, landmarks=False):
        assert landmarks is True
        self.last_image = image
        if not self.faces:
            return None, [None], None
        boxes = np.array([f[0] for f in self.faces], dtype=np.float32)
        probs = np.array([f[1] for f in self.faces], dtype=np.float32)
        points = np.array([f[2] for f in self.faces], dtype=np.float32)
        return boxes, probs, points


def face(x, y, w, h, prob=0.99):
    """Un visage au format MTCNN : boîte (x1, y1, x2, y2), probabilité, 5 points."""
    points = [[x + 0.3 * w, y + 0.35 * h], [x + 0.7 * w, y + 0.35 * h], [x + 0.5 * w, y + 0.55 * h],
              [x + 0.35 * w, y + 0.8 * h], [x + 0.65 * w, y + 0.8 * h]]
    return [x, y, x + w, y + h], prob, points


def make_detector(faces, score_threshold=0.9, min_face_size=60, max_side=960):
    return FaceDetector(score_threshold=score_threshold, min_face_size=min_face_size,
                        max_side=max_side, mtcnn=FakeMTCNN(faces))


def blank(h=480, w=640):
    return np.zeros((h, w, 3), np.uint8)


def test_no_face_returns_empty_list():
    assert make_detector([]).detect_faces(blank()) == []


def test_parses_boxes_landmarks_and_sorts_by_size():
    detections = make_detector([face(400, 100, 80, 80), face(100, 100, 200, 200)]).detect_faces(blank())
    assert [d.box for d in detections] == [(100, 100, 200, 200), (400, 100, 80, 80)]
    assert detections[0].landmarks.shape == (5, 2)
    assert np.allclose(detections[0].landmarks[0], [160, 170])     # œil gauche
    assert detections[0].confidence > 0.9


def test_low_confidence_faces_are_filtered_out():
    detections = make_detector([face(100, 100, 150, 150, prob=0.80),
                                face(300, 100, 150, 150, prob=0.99)]).detect_faces(blank())
    assert len(detections) == 1 and detections[0].box[0] == 300


def test_small_faces_are_filtered_out():
    detections = make_detector([face(100, 100, 40, 40), face(300, 100, 100, 100)],
                               min_face_size=60).detect_faces(blank())
    assert len(detections) == 1 and detections[0].box[2] == 100


def test_min_face_size_zero_keeps_every_face():
    detections = make_detector([face(10, 10, 12, 12), face(300, 100, 100, 100)],
                               min_face_size=0).detect_faces(blank())
    assert len(detections) == 2


def test_box_is_clipped_to_image():
    (detection,) = make_detector([face(-20, 400, 120, 120)]).detect_faces(blank())
    x, y, w, h = detection.box
    assert x == 0 and y == 400 and x + w <= 640 and y + h <= 480


def test_image_is_converted_to_rgb():
    image = blank(100, 100)
    image[..., 0] = 255                                  # canal bleu en BGR
    detector = make_detector([])
    detector.detect_faces(image)
    assert detector._mtcnn.last_image[0, 0].tolist() == [0, 0, 255]   # bleu en dernier en RGB


def test_large_images_are_downscaled_and_boxes_scaled_back():
    scale = 960 / 2560
    detector = make_detector([face(500 * scale, 400 * scale, 600 * scale, 600 * scale)], max_side=960)
    (detection,) = detector.detect_faces(blank(1920, 2560))     # 2560 px -> réduit à 960
    assert detector._mtcnn.last_image.shape[:2] == (720, 960)
    x, y, w, h = detection.box
    assert abs(x - 500) <= 2 and abs(y - 400) <= 2 and abs(w - 600) <= 2
    assert abs(detection.landmarks[0, 0] - (500 + 0.3 * 600)) <= 2


def test_detect_contract_returns_plain_boxes():
    assert make_detector([face(100, 100, 200, 200)]).detect(blank()) == [(100, 100, 200, 200)]
