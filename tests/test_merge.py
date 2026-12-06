import numpy as np
import pytest

from src import config, security
from src.recognition.merge import merge_stores
from src.recognition.store import EmbeddingStore
from tests.helpers import make_people


def person_store(name, per_person=5, seed=0):
    names, vectors = make_people([name], per_person=per_person, seed=seed)
    splits = ["train"] * (per_person - 1) + ["test"]
    return EmbeddingStore(names, vectors, splits)


def test_merge_keeps_every_person_and_split():
    asma, hind = person_store("asma", seed=1), person_store("hind", seed=2)
    merged = merge_stores([asma, hind])

    assert len(merged) == 10
    assert merged.people() == ["asma", "hind"]
    assert len(merged.subset(splits=("test",))) == 2
    assert np.allclose(merged.embeddings[:5], asma.embeddings)
    assert np.allclose(merged.embeddings[5:], hind.embeddings)


def test_merge_includes_unknown_folder():
    unknown = person_store(config.UNKNOWN_FOLDER, seed=3)
    merged = merge_stores([person_store("hind"), unknown])
    assert merged.people() == ["hind"]
    assert len(merged.subset(include_unknown=True)) == 10


def test_same_person_in_two_files_is_rejected():
    with pytest.raises(ValueError, match="hind"):
        merge_stores([person_store("hind", seed=1), person_store("hind", seed=2)],
                     sources=["a.faceteam", "b.faceteam"])


def test_incompatible_dimensions_are_rejected():
    small = EmbeddingStore(["asma"], np.ones((1, 4)), ["train"])
    with pytest.raises(ValueError):
        merge_stores([small, person_store("hind")])


def test_empty_input_is_rejected():
    with pytest.raises(ValueError):
        merge_stores([])


def test_merge_encrypted_files_round_trip(tmp_path):
    key = security.generate_key(tmp_path / "secret.key")
    paths = []
    for i, name in enumerate(["asma", "hind"]):
        path = tmp_path / f"{name}.faceteam"
        person_store(name, seed=i).save(path, key=key)
        paths.append(path)

    stores = [EmbeddingStore.load(p, key=key) for p in paths]
    out = tmp_path / "db.faceteam"
    merge_stores(stores).save(out, key=key)

    loaded = EmbeddingStore.load(out, key=key)
    assert loaded.people() == ["asma", "hind"]
    assert len(loaded) == 10
