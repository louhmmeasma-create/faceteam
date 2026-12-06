import numpy as np
import pytest

from src import config
from src.detection.preprocess import (
    ARCFACE_TEMPLATE_112, align_face, crop_face, landmark_template, preprocess_face,
)
from src.utils import list_enroll_test, split_files


def random_image(h=480, w=640, seed=0):
    return np.random.default_rng(seed).integers(0, 255, size=(h, w, 3), dtype=np.uint8)


def test_align_with_template_landmarks_is_identity():
    image = random_image(112, 112)
    aligned = align_face(image, ARCFACE_TEMPLATE_112, size=112)
    assert aligned.shape == (112, 112, 3)
    assert np.abs(aligned.astype(int) - image.astype(int)).max() <= 2


def test_align_output_size():
    image = random_image()
    landmarks = landmark_template(160) + [200, 100]          # visage "ailleurs" dans l'image
    assert align_face(image, landmarks).shape == (config.FACE_SIZE, config.FACE_SIZE, 3)


def test_crop_face_handles_box_at_image_border():
    image = random_image()
    for box in [(0, 0, 100, 100), (560, 380, 100, 100), (300, 200, 120, 160)]:
        assert crop_face(image, box).shape == (config.FACE_SIZE, config.FACE_SIZE, 3)


def test_crop_without_margin_is_the_box_resized():
    image = random_image(320, 320)
    out = crop_face(image, (0, 0, 320, 320), margin=0, size=160)
    expected = image[::2, ::2]
    assert np.abs(out.astype(int) - expected.astype(int)).mean() < 40   # même contenu, réduit


def test_crop_margin_follows_mtcnn_convention():
    # Une boîte blanche sur fond noir : avec margin=14, elle occupe 146 px sur 160.
    image = np.zeros((400, 400, 3), np.uint8)
    image[100:300, 100:300] = 255
    out = crop_face(image, (100, 100, 200, 200), margin=14, size=160)
    white = np.flatnonzero(out[80, :, 0] > 127)
    assert abs(len(white) - 146) <= 2


def test_preprocess_default_method_is_crop():
    image = random_image()
    box = (200, 150, 120, 120)
    landmarks = landmark_template(120) + [200, 150]
    out = preprocess_face(image, box, landmarks, method=None)
    assert out.shape == (config.FACE_SIZE, config.FACE_SIZE, 3)
    if config.ALIGN_METHOD == "crop":
        assert np.array_equal(out, crop_face(image, box))


def test_preprocess_landmarks_method_aligns():
    image = random_image()
    landmarks = landmark_template(120) + [200, 150]
    out = preprocess_face(image, (200, 150, 120, 120), landmarks, method="landmarks")
    assert np.array_equal(out, align_face(image, landmarks))


def test_preprocess_falls_back_to_crop_without_landmarks():
    image = random_image()
    out = preprocess_face(image, (200, 150, 120, 120), landmarks=None, method="landmarks")
    assert out.shape == (config.FACE_SIZE, config.FACE_SIZE, 3)


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        preprocess_face(random_image(), (0, 0, 50, 50), method="autre")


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


def test_list_enroll_test_reads_both_folders(tmp_path):
    person = tmp_path / "ID_01"
    for sub, names in (("inscription", ["a.jpg", "b.jpg"]), ("test", ["c.jpg"])):
        (person / sub).mkdir(parents=True)
        for name in names:
            (person / sub / name).write_bytes(b"x")
    enroll, test = list_enroll_test(person)
    assert [p.name for p in enroll] == ["a.jpg", "b.jpg"]
    assert [p.name for p in test] == ["c.jpg"]


def test_list_enroll_test_missing_folders(tmp_path):
    assert list_enroll_test(tmp_path / "ID_99") == ([], [])