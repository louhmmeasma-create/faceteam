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


def test_build_store_splits_and_unknown(tmp_path):
    raw = tmp_path / "raw"
    make_photos(raw / "asma", 10)
    make_photos(raw / "hind", 10)
    make_photos(raw / config.UNKNOWN_FOLDER, 3)
    processed = tmp_path / "processed"

    store, stats = build_store(raw, FakeDetector(), FakeEmbedder(), test_ratio=0.2,
                               processed_dir=processed, verbose=False)

    assert store.people() == ["asma", "hind"]
    assert stats["asma"]["utilisées"] == 10
    for person in ("asma", "hind"):
        mask = store.names == person
        assert (store.splits[mask] == "test").sum() == 2
        assert (store.splits[mask] == "train").sum() == 8
    unknown = store.names == config.UNKNOWN_FOLDER
    assert unknown.sum() == 3 and set(store.splits[unknown]) == {"test"}   # inconnus = test seulement
    assert store.embeddings.shape == (23, config.EMBEDDING_DIM)
    assert len(list_images(processed / "asma")) == 10                      # visages recadrés sauvegardés


def test_build_store_counts_photos_without_face(tmp_path):
    raw = tmp_path / "raw"
    make_photos(raw / "safae", 10, blank=3)                                # 3 photos noires
    store, stats = build_store(raw, NoFaceOnBlankDetector(), FakeEmbedder(), verbose=False)
    assert stats["safae"]["sans visage"] == 3
    assert stats["safae"]["utilisées"] == 7
    assert len(store) == 7


def test_build_store_is_reproducible(tmp_path):
    raw = tmp_path / "raw"
    make_photos(raw / "khadija", 12)
    first, _ = build_store(raw, FakeDetector(), FakeEmbedder(), verbose=False)
    second, _ = build_store(raw, FakeDetector(), FakeEmbedder(), verbose=False)
    assert first.splits.tolist() == second.splits.tolist()
