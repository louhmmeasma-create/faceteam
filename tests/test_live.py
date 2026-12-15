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


# --------------------------------------------------------------------------- confirmation stricte
from src.ui.live import IdentityConfirmer, VERIFYING


def _face(name="ID_01", score=0.9, liveness="live", box=(100, 100, 80, 80)):
    return FaceResult(box, name, score, liveness)


def test_name_hidden_until_confirmed_several_times():
    conf = IdentityConfirmer(threshold=0.67, needed=3, margin=0.03)
    states = [conf.update([_face()])[0].liveness for _ in range(3)]
    assert states == [VERIFYING, VERIFYING, "live"]


def test_one_wrong_name_resets_the_count():
    conf = IdentityConfirmer(threshold=0.67, needed=3, margin=0.03)
    conf.update([_face("ID_01")])
    conf.update([_face("ID_01")])
    assert conf.update([_face("ID_02")])[0].liveness == VERIFYING     # erreur isolée : on repart de zéro
    assert conf.update([_face("ID_01")])[0].liveness == VERIFYING
    assert conf.update([_face("ID_01")])[0].liveness == VERIFYING
    assert conf.update([_face("ID_01")])[0].liveness == "live"


def test_score_must_exceed_threshold_plus_margin():
    conf = IdentityConfirmer(threshold=0.67, needed=2, margin=0.03)
    for _ in range(5):
        assert conf.update([_face(score=0.68)])[0].liveness == VERIFYING   # trop juste
    assert conf.update([_face(score=0.75)])[0].liveness == VERIFYING
    assert conf.update([_face(score=0.75)])[0].liveness == "live"


def test_spoof_and_unknown_are_left_untouched():
    conf = IdentityConfirmer(threshold=0.67, needed=3)
    assert conf.update([_face(liveness="spoof")])[0].liveness == "spoof"
    assert conf.update([_face(name="Inconnu", score=0.3, liveness="live")])[0].liveness == "live"


def test_verifying_faces_are_not_counted_present():
    sess = S.AttendanceSession(["ID_01"], clock=lambda: datetime(2026, 12, 15, 9, 0, 0))
    verifying = FaceResult((10, 10, 100, 100), "ID_01", 0.9, VERIFYING)
    assert sess.observe([verifying]) == []
    assert sess.summary()["present"] == 0


def test_iter_live_hides_the_name_then_confirms():
    sess = S.AttendanceSession(["ID_01"], clock=lambda: datetime(2026, 12, 15, 9, 0, 0))
    pipeline = FakePipeline([_face()])
    frames = list(iter_live(FakeCapture(frames=4), pipeline, sess, skip=1,
                            confirmer=IdentityConfirmer(threshold=0.67, needed=3)))
    assert [f.results[0].liveness for f in frames] == [VERIFYING, VERIFYING, "live", "live"]
    assert sess.summary()["present"] == 1
