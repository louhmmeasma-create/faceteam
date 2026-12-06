"""Test de l'embedder FaceNet avec un faux réseau (aucun téléchargement de poids)."""
import numpy as np
import pytest

from src import config
from src.recognition.embedder import EMBEDDING_DIM, FaceEmbedder, prepare_batch


def faces(n, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 255, size=(config.FACE_SIZE, config.FACE_SIZE, 3), dtype=np.uint8)
            for _ in range(n)]


def test_prepare_batch_is_rgb_standardized_channels_first():
    face = np.zeros((config.FACE_SIZE, config.FACE_SIZE, 3), np.uint8)
    face[..., 0] = 255                                   # bleu (BGR)
    batch = prepare_batch([face])
    assert batch.shape == (1, 3, config.FACE_SIZE, config.FACE_SIZE)
    assert batch.dtype == np.float32
    assert np.isclose(batch[0, 2].mean(), (255 - 127.5) / 128)   # bleu = 3e canal en RGB
    assert np.isclose(batch[0, 0].mean(), -127.5 / 128)


def test_prepare_batch_resizes_other_sizes():
    assert prepare_batch([np.zeros((100, 80, 3), np.uint8)]).shape == (1, 3, 160, 160)


class FakeFaceNet:
    """Projection linéaire fixe vers 512 dimensions (non normalisée exprès)."""
    def __init__(self):
        import torch
        generator = torch.Generator().manual_seed(0)
        self.weights = torch.randn(3 * 8 * 8, EMBEDDING_DIM, generator=generator)
        self.calls = 0

    def __call__(self, tensor):
        import torch
        self.calls += 1
        assert tensor.shape[1:] == (3, config.FACE_SIZE, config.FACE_SIZE)
        small = torch.nn.functional.adaptive_avg_pool2d(tensor, 8).flatten(1)
        return 5.0 * small @ self.weights


def test_embed_batch_returns_normalized_512_vectors():
    pytest.importorskip("torch")
    model = FakeFaceNet()
    embedder = FaceEmbedder(model=model, batch_size=2)
    vectors = embedder.embed_batch(faces(5))
    assert vectors.shape == (5, EMBEDDING_DIM)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    assert model.calls == 3                              # 5 visages par lots de 2


def test_embed_matches_batch_and_empty_input():
    pytest.importorskip("torch")
    embedder = FaceEmbedder(model=FakeFaceNet())
    sample = faces(3, seed=1)
    assert embedder.embed(sample[0]).shape == (EMBEDDING_DIM,)
    assert np.allclose(embedder.embed(sample[1]), embedder.embed_batch(sample)[1], atol=1e-5)
    assert embedder.embed_batch([]).shape == (0, EMBEDDING_DIM)
