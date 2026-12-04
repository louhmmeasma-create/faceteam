import numpy as np
import pytest

from src import config
from src.detection.preprocess import ARCFACE_TEMPLATE_112, align_face, crop_face, preprocess_face
from src.utils import split_files


def random_image(h=480, w=640, seed=0):
    return np.random.default_rng(seed).integers(0, 255, size=(h, w, 3), dtype=np.uint8)


def test_align_with_template_landmarks_is_identity():
    image = random_image(112, 112)
    aligned = align_face(image, ARCFACE_TEMPLATE_112, size=112)
    assert aligned.shape == (112, 112, 3)
    assert np.abs(aligned.astype(int) - image.astype(int)).max() <= 2


def test_align_output_size():
    image = random_image()
    landmarks = ARCFACE_TEMPLATE_112 * 1.5 + [200, 100]        # visage "ailleurs" dans l'image
    assert align_face(image, landmarks).shape == (config.FACE_SIZE, config.FACE_SIZE, 3)


def test_crop_face_handles_box_at_image_border():
    image = random_image()
    for box in [(0, 0, 100, 100), (560, 380, 100, 100), (300, 200, 120, 160)]:
        assert crop_face(image, box).shape == (config.FACE_SIZE, config.FACE_SIZE, 3)


def test_preprocess_falls_back_to_crop_without_landmarks():
    image = random_image()
    out = preprocess_face(image, (200, 150, 120, 120), landmarks=None)
    assert out.shape == (config.FACE_SIZE, config.FACE_SIZE, 3)


def test_split_files_is_reproducible_and_disjoint():
    files = [f"img_{i:03d}.jpg" for i in range(30)]
    train1, test1 = split_files(files, 0.2, seed=42)
    train2, test2 = split_files(files, 0.2, seed=42)
    assert (train1, test1) == (train2, test2)
    assert len(test1) == 6 and len(train1) == 24
    assert not set(train1) & set(test1)


@pytest.mark.parametrize("n", [0, 1, 4])
def test_split_files_small_sets_go_to_train(n):
    files = [f"img_{i}.jpg" for i in range(n)]
    assert split_files(files) == (sorted(files), [])
