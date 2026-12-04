import numpy as np

from src.antispoofing.liveness import BLURRY, COLLECTING, LIVE, SPOOF, LivenessChecker
from src.detection.preprocess import ARCFACE_TEMPLATE_112

BOX = (100, 100, 160, 160)


def sharp_frame(seed=0):
    return np.random.default_rng(seed).integers(0, 255, size=(480, 640, 3), dtype=np.uint8)


def landmarks_in_box(rng, jitter):
    """Points du visage (gabarit 112x112 étiré dans BOX) + bruit en proportion de la boîte."""
    x, y, w, h = BOX
    base = ARCFACE_TEMPLATE_112 / 112.0 * [w, h] + [x, y]
    return base + rng.normal(scale=jitter * w, size=(5, 2))


def run(checker, jitter, frames=None, seed=0):
    rng = np.random.default_rng(seed)
    frame = sharp_frame()
    result = None
    for _ in range(frames or checker.window):
        result = checker.check(frame, BOX, landmarks_in_box(rng, jitter))
    return result


def test_collects_before_deciding():
    checker = LivenessChecker(window=10)
    rng = np.random.default_rng(0)
    first = checker.check(sharp_frame(), BOX, landmarks_in_box(rng, 0.01))
    assert first.status == COLLECTING and not first.live


def test_static_face_is_spoof():
    checker = LivenessChecker(window=15, min_motion=0.01)
    result = run(checker, jitter=0.0005)         # quasiment immobile : photo posée
    assert result.status == SPOOF and not result.live


def test_moving_face_is_live():
    checker = LivenessChecker(window=15, min_motion=0.01)
    result = run(checker, jitter=0.03)           # clignements / expressions
    assert result.status == LIVE and result.live
    assert result.motion >= 0.01


def test_blurry_frame_is_flagged():
    checker = LivenessChecker(window=5, min_sharpness=20.0)
    flat = np.full((480, 640, 3), 128, dtype=np.uint8)   # aucune texture : variance 0
    result = checker.check(flat, BOX, ARCFACE_TEMPLATE_112 + 100)
    assert result.status == BLURRY


def test_face_jumping_resets_history():
    checker = LivenessChecker(window=5)
    run(checker, jitter=0.03, frames=5)
    far_box = (400, 300, 160, 160)
    result = checker.check(sharp_frame(), far_box, ARCFACE_TEMPLATE_112 + 300)
    assert result.status == COLLECTING            # nouvelle personne : on repart de zéro


def test_is_live_contract_returns_bool():
    checker = LivenessChecker(window=3, min_motion=0.01)
    rng = np.random.default_rng(1)
    outcomes = [checker.is_live(sharp_frame(), BOX, landmarks_in_box(rng, 0.03)) for _ in range(3)]
    assert outcomes[:2] == [False, False]
    assert isinstance(outcomes[2], bool)
