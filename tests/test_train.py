"""Test de la construction de la base (train.build_store) avec faux détecteur/embedder."""
import numpy as np

from src import config
from src.detection.detector import Detection
from src.detection.preprocess import ARCFACE_TEMPLATE_112
from src.recognition.train import build_store
from src.utils import list_images, write_image


class FakeDetector:
    """Détecte un visage partout, sauf dans les images dont le nom contient 'noface'."""
    def detect_faces(self, image):
        return [Detection((50, 50, 150, 150), 0.99, (ARCFACE_TEMPLATE_112 * 1.3 + 50).astype(np.float32))]


class NoFaceOnBlankDetector(FakeDetector):
    def detect_faces(self, image):
        return [] if image.max() == 0 else super().detect_faces(image)


class FakeEmbedder:
    def embed_batch(self, faces):
        rng = np.random.default_rng(len(faces))
        vectors = rng.normal(size=(len(faces), config.EMBEDDING_DIM)).astype(np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def make_photos(folder, count, blank=0):
    rng = np.random.default_rng(0)
    for i in range(count):
        image = rng.integers(1, 255, size=(300, 300, 3), dtype=np.uint8)
        if i < blank:
            image[:] = 0
        write_image(folder / f"img_{i:03d}.jpg", image)


def test_build_store_enroll_test_and_unknown(tmp_path):
    raw = tmp_path / "raw"
    for person in ("ID_01", "ID_02"):
        make_photos(raw / person / config.ENROLL_DIRNAME, 8)
        make_photos(raw / person / config.TEST_DIRNAME, 3)
    make_photos(raw / config.UNKNOWN_FOLDER, 3)
    processed = tmp_path / "processed"

    store, stats = build_store(raw, FakeDetector(), FakeEmbedder(),
                               processed_dir=processed, verbose=False)

    assert store.people() == ["ID_01", "ID_02"]
    assert stats["ID_01"]["utilisées"] == 11
    assert stats["ID_01"]["inscription"] == 8 and stats["ID_01"]["test"] == 3
    for person in ("ID_01", "ID_02"):
        mask = store.names == person
        assert (store.splits[mask] == "train").sum() == 8      # photos du dossier inscription
        assert (store.splits[mask] == "test").sum() == 3       # photos du dossier test
    unknown = store.names == config.UNKNOWN_FOLDER
    assert unknown.sum() == 3 and set(store.splits[unknown]) == {"test"}   # inconnus = test seulement
    assert store.embeddings.shape == (25, config.EMBEDDING_DIM)
    # visages recadrés sauvegardés, sans collision entre inscription et test (mêmes noms de fichiers)
    assert len(list_images(processed / "ID_01" / config.ENROLL_DIRNAME)) == 8
    assert len(list_images(processed / "ID_01" / config.TEST_DIRNAME)) == 3


def test_build_store_counts_photos_without_face(tmp_path):
    raw = tmp_path / "raw"
    make_photos(raw / "ID_03" / config.ENROLL_DIRNAME, 10, blank=3)        # 3 photos noires
    store, stats = build_store(raw, NoFaceOnBlankDetector(), FakeEmbedder(), verbose=False)
    assert stats["ID_03"]["sans visage"] == 3
    assert stats["ID_03"]["utilisées"] == 7
    assert len(store) == 7


def test_build_store_does_not_mix_enroll_and_test(tmp_path):
    raw = tmp_path / "raw"
    make_photos(raw / "ID_04" / config.ENROLL_DIRNAME, 5)                  # pas de dossier test
    store, _ = build_store(raw, FakeDetector(), FakeEmbedder(), verbose=False)
    assert set(store.splits.tolist()) == {"train"}                         # aucun découpage au hasard
    assert len(store) == 5


def test_build_store_is_deterministic(tmp_path):
    raw = tmp_path / "raw"
    make_photos(raw / "ID_05" / config.ENROLL_DIRNAME, 6)
    make_photos(raw / "ID_05" / config.TEST_DIRNAME, 2)
    first, _ = build_store(raw, FakeDetector(), FakeEmbedder(), verbose=False)
    second, _ = build_store(raw, FakeDetector(), FakeEmbedder(), verbose=False)
    assert first.splits.tolist() == second.splits.tolist()
    assert first.splits.tolist().count("test") == 2