import numpy as np
import pytest

from src import config, security
from src.recognition.store import EmbeddingStore
from tests.helpers import make_people


def make_store():
    names, vectors = make_people(["asma", "hind"], per_person=4, seed=5)
    names += [config.UNKNOWN_FOLDER] * 2
    vectors = np.vstack([vectors, make_people(["x"], per_person=2, seed=6)[1]])
    splits = ["train", "train", "train", "test"] * 2 + ["test", "test"]
    return EmbeddingStore(names, vectors, splits)


def test_subset_filters_split_and_unknown():
    store = make_store()
    assert len(store) == 10
    assert len(store.subset(splits=("train",))) == 6
    assert len(store.subset(splits=("test",))) == 2          # sans unknown
    assert len(store.subset(splits=("test",), include_unknown=True)) == 4
    assert store.people() == ["asma", "hind"]


def test_save_and_load_plain(tmp_path):
    store = make_store()
    path = tmp_path / "db.faceteam"
    store.save(path)
    loaded = EmbeddingStore.load(path)
    assert loaded.names.tolist() == store.names.tolist()
    assert np.allclose(loaded.embeddings, store.embeddings)


def test_save_and_load_encrypted(tmp_path):
    store = make_store()
    key = security.generate_key(tmp_path / "secret.key")
    path = tmp_path / "db.faceteam"
    store.save(path, key=key)

    assert not path.read_bytes().startswith(b"PK")           # illisible sans la clé
    loaded = EmbeddingStore.load(path, key=key)
    assert np.allclose(loaded.embeddings, store.embeddings)

    with pytest.raises(RuntimeError):                        # clé manquante
        EmbeddingStore.load(path)
    with pytest.raises(ValueError):                          # mauvaise clé
        EmbeddingStore.load(path, key=security.generate_key(tmp_path / "other.key"))


def test_length_mismatch_is_rejected():
    with pytest.raises(ValueError):
        EmbeddingStore(["a", "b"], np.zeros((3, 4)), ["train", "train"])
