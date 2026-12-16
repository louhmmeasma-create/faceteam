"""Tests de la boucle vidéo avec une fausse caméra et un faux pipeline."""
from datetime import datetime

import numpy as np

from src.pipeline import FaceResult
from src.ui.live import iter_live
from src.ui import session as S


class FakeCapture:
    def __init__(self, frames=None, width=640, textured=False):
        self.frames = frames if frames is not None else 1000
        self.width = width
        # image nette et FIXE (une "photo") : le détecteur d'usurpation la juge nette mais immobile
        self._image = (np.random.default_rng(0).integers(0, 255, size=(480, width, 3), dtype=np.uint8)
                       if textured else np.zeros((480, width, 3), dtype=np.uint8))
        self.reads = 0
        self.released = False
        self.rewinds = 0

    def read(self):
        if self.reads >= self.frames:
            return False, None
        self.reads += 1
        return True, self._image.copy()

    def set(self, prop, value):
        self.rewinds += 1
        self.reads = 0
        return True

    def release(self):
        self.released = True


class FakePipeline:
    def __init__(self, results):
        self.results = results
        self.calls = 0

    def process(self, frame):
        self.calls += 1
        return self.results


def session():
    return S.AttendanceSession(["ID_01"], clock=datetime.now)


def test_analyzes_one_frame_out_of_skip_and_marks_attendance():
    pipeline = FakePipeline([FaceResult((100, 100, 120, 120), "ID_01", 0.9, "disabled")])
    capture, sess = FakeCapture(), session()
    frames = list(iter_live(capture, pipeline, sess, skip=3, max_frames=9))
    assert len(frames) == 9 and pipeline.calls == 3
    assert [f.analyzed for f in frames][:4] == [True, False, False, True]
    assert frames[0].new_arrivals == ["ID_01"] and frames[3].new_arrivals == []
    assert sess.present() == ["ID_01"]
    assert all(f.latency_ms >= 0 for f in frames)
    assert capture.released                          # la caméra est toujours relâchée


def test_image_is_annotated_and_shrunk_for_display():
    pipeline = FakePipeline([FaceResult((100, 100, 120, 120), "ID_01", 0.9, "disabled")])
    frame = next(iter_live(FakeCapture(width=1600), pipeline, session(), skip=1, max_frames=1))
    assert frame.image.shape[1] == 800 and frame.image.shape[0] == 240
    assert frame.image.any()                          # le cadre et le nom ont été dessinés


def test_camera_is_released_when_the_consumer_stops_early():
    capture = FakeCapture()
    stream = iter_live(capture, FakePipeline([]), session(), skip=1)
    next(stream)
    stream.close()
    assert capture.released


def test_stops_when_the_video_ends():
    capture = FakeCapture(frames=5)
    frames = list(iter_live(capture, FakePipeline([]), session(), skip=1))
    assert len(frames) == 5 and capture.released


def test_video_can_loop():
    capture = FakeCapture(frames=4)
    frames = list(iter_live(capture, FakePipeline([]), session(), skip=1, loop_video=True, max_frames=10))
    assert len(frames) == 10 and capture.rewinds >= 2
