import cv2
import numpy as np

from src import config
from src.antispoofing.liveness import BLURRY, COLLECTING, LIVE, SPOOF, LivenessChecker

BOX = (100, 100, 160, 160)
JITTER_BOXES = [(100, 100, 160, 160), (103, 98, 160, 160), (97, 102, 160, 160)]   # la boîte du détecteur tremble


def sharp_frame(seed=0):
    return np.random.default_rng(seed).integers(0, 255, size=(480, 640, 3), dtype=np.uint8)


def smooth_frame(seed=0):
    """Image lisse (comme un visage) : un décalage de quelques pixels change peu ses détails."""
    noise = np.random.default_rng(seed).integers(0, 255, size=(480, 640), dtype=np.uint8)
    gray = cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 4), None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def test_config_follows_specification():
    assert config.LIVENESS_FRAMES == 3
    assert config.LIVENESS_MIN_DIFF > 0 and config.LIVENESS_PATCH_SIZE > 0


def test_collects_before_deciding():
    checker = LivenessChecker(frames=3)
    first = checker.check(sharp_frame(), BOX)
    second = checker.check(sharp_frame(), BOX)
    assert first.status == COLLECTING and second.status == COLLECTING
    assert not first.live and not second.live


def test_identical_frames_are_spoof():
    checker = LivenessChecker(frames=3, min_diff=3.0)
    frame = sharp_frame()                                    # photo posée : image identique
    result = [checker.check(frame, BOX) for _ in range(3)][-1]
    assert result.status == SPOOF and not result.live
    assert result.motion == 0.0


def test_changing_frames_are_live():
    checker = LivenessChecker(frames=3, min_diff=3.0)
    result = [checker.check(sharp_frame(seed), BOX) for seed in range(3)][-1]
    assert result.status == LIVE and result.live
    assert result.motion >= 3.0


def test_global_brightness_change_is_not_motion():
    checker = LivenessChecker(frames=3, min_diff=3.0)
    base = sharp_frame().astype(np.int16)
    frames = [np.clip(base + shift, 0, 255).astype(np.uint8) for shift in (0, 5, -5)]
    result = [checker.check(f, BOX) for f in frames][-1]
    assert result.status == SPOOF                            # mêmes pixels, seulement plus clairs ou sombres


def test_only_last_three_frames_count():
    checker = LivenessChecker(frames=3, min_diff=3.0)
    for seed in range(4):                                    # un visage qui bouge
        checker.check(sharp_frame(seed), BOX)
    still = sharp_frame(99)
    results = [checker.check(still, BOX) for _ in range(3)]  # puis il se fige
    assert results[-1].status == SPOOF


def test_blurry_frame_is_flagged():
    checker = LivenessChecker(frames=3, min_sharpness=20.0)
    flat = np.full((480, 640, 3), 128, dtype=np.uint8)       # aucune texture : variance 0
    assert checker.check(flat, BOX).status == BLURRY


def test_face_jumping_resets_history():
    checker = LivenessChecker(frames=3)
    for seed in range(3):
        checker.check(sharp_frame(seed), BOX)
    far_box = (400, 300, 160, 160)
    result = checker.check(sharp_frame(7), far_box)
    assert result.status == COLLECTING                       # nouvelle personne : on repart de zéro


def test_box_outside_image_does_not_crash():
    checker = LivenessChecker(frames=3, min_sharpness=0.0)
    assert checker.check(sharp_frame(), (900, 900, 50, 50)).status in (COLLECTING, BLURRY)


def test_is_live_contract_returns_bool():
    checker = LivenessChecker(frames=3, min_diff=3.0)
    outcomes = [checker.is_live(sharp_frame(seed), BOX, None) for seed in range(3)]
    assert outcomes[:2] == [False, False]
    assert isinstance(outcomes[2], bool)


def test_config_has_shift_and_blur_settings():
    assert config.LIVENESS_MAX_SHIFT >= 0
    assert config.LIVENESS_BLUR_KERNEL >= 1


def test_still_photo_with_jittering_box_is_spoof():
    checker = LivenessChecker(frames=3, min_sharpness=0.0)
    photo = smooth_frame()                                   # photo posée, mais la boîte du détecteur tremble
    result = [checker.check(photo, box) for box in JITTER_BOXES][-1]
    assert result.status == SPOOF
    assert result.motion < config.LIVENESS_MIN_DIFF


def test_shift_compensation_is_what_blocks_the_photo():
    photo = smooth_frame()
    without = LivenessChecker(frames=3, min_sharpness=0.0, max_shift=0)
    result = [without.check(photo, box) for box in JITTER_BOXES][-1]
    assert result.status == LIVE                             # sans compensation, la photo passerait


def test_blink_is_still_live_with_jittering_box():
    checker = LivenessChecker(frames=3, min_sharpness=0.0)
    photo = smooth_frame()
    frames = []
    for k in range(3):
        frame = photo.copy()
        if k % 2 == 1:
            frame[140:170, 120:200] = 0                      # zone sombre : une paupière qui se ferme
        frames.append(frame)
    result = [checker.check(f, box) for f, box in zip(frames, JITTER_BOXES)][-1]
    assert result.status == LIVE                             # un vrai changement n'est pas effacé par la compensation
