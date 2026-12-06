import numpy as np
import pytest

from src import config, security
from src.recognition.merge import default_inputs, merge_stores
from src.recognition.store import EmbeddingStore
from tests.helpers import make_people


def person_store(name, per_person=5, seed=0):
    names, vectors = make_people([name], per_person=per_person, seed=seed)
    splits = ["train"] * (per_person - 1) + ["test"]
    return EmbeddingStore(names, vectors, splits)


def test_merge_keeps_every_person_and_split():
    first, second = person_store("ID_01", seed=1), person_store("ID_02", seed=2)
    merged = merge_stores([first, second])

    assert len(merged) == 10
    assert merged.people() == ["ID_01", "ID_02"]
    assert len(merged.subset(splits=("test",))) == 2
    assert np.allclose(merged.embeddings[:5], first.embeddings)
    assert np.allclose(merged.embeddings[5:], second.embeddings)


def test_merge_includes_unknown_folder():
    unknown = person_store(config.UNKNOWN_FOLDER, seed=3)
    merged = merge_stores([person_store("ID_02"), unknown])
    assert merged.people() == ["ID_02"]
    assert len(merged.subset(include_unknown=True)) == 10


def test_same_person_in_two_files_is_rejected():
    with pytest.raises(ValueError, match="ID_02"):
        merge_stores([person_store("ID_02", seed=1), person_store("ID_02", seed=2)],
                     sources=["a.faceteam", "b.faceteam"])


def test_incompatible_dimensions_are_rejected():
    small = EmbeddingStore(["ID_01"], np.ones((1, 4)), ["train"])
    with pytest.raises(ValueError):
        merge_stores([small, person_store("ID_02")])


def test_empty_input_is_rejected():
    with pytest.raises(ValueError):
        merge_stores([])


def test_merge_encrypted_files_round_trip(tmp_path):
    key = security.generate_key(tmp_path / "secret.key")
    paths = []
    for i, name in enumerate(["ID_01", "ID_02"]):
        path = tmp_path / f"{name}.faceteam"
        person_store(name, seed=i).save(path, key=key)
        paths.append(path)

    stores = [EmbeddingStore.load(p, key=key) for p in paths]
    out = tmp_path / "db.faceteam"
    merge_stores(stores).save(out, key=key)

    loaded = EmbeddingStore.load(out, key=key)
    assert loaded.people() == ["ID_01", "ID_02"]
    assert len(loaded) == 10


def test_default_inputs_takes_all_faceteam_except_db(tmp_path):
    for name in ("ID_01.faceteam", "ID_02.faceteam", config.DB_PATH.name, "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    found = default_inputs(tmp_path)
    assert [p.name for p in found] == ["ID_01.faceteam", "ID_02.faceteam"]


def test_default_inputs_excludes_the_output_file(tmp_path):
    for name in ("ID_01.faceteam", "resultat.faceteam"):
        (tmp_path / name).write_bytes(b"x")
    found = default_inputs(tmp_path, out=tmp_path / "resultat.faceteam")
    assert [p.name for p in found] == ["ID_01.faceteam"]


def test_default_inputs_empty_folder(tmp_path):
    assert default_inputs(tmp_path) == []