import pytest

from src import config
from src.data_collection.capture_webcam import default_count, sanitize_id, target_folder


def test_sanitize_id_uppercases_and_cleans():
    assert sanitize_id(" id_01 ") == "ID_01"
    assert sanitize_id("ID 02!") == "ID02"


def test_sanitize_id_keeps_unknown_folder():
    assert sanitize_id("Unknown") == config.UNKNOWN_FOLDER


def test_sanitize_id_rejects_empty():
    with pytest.raises(SystemExit):
        sanitize_id("   ")


def test_target_folder_by_mode(tmp_path):
    assert target_folder(tmp_path, "ID_01", "inscription") == tmp_path / "ID_01" / "inscription"
    assert target_folder(tmp_path, "ID_01", "test") == tmp_path / "ID_01" / "test"


def test_target_folder_unknown_has_no_subfolder(tmp_path):
    assert target_folder(tmp_path, config.UNKNOWN_FOLDER, "test") == tmp_path / config.UNKNOWN_FOLDER


def test_default_count_depends_on_mode():
    assert default_count("inscription") == config.ENROLL_DEFAULT_COUNT == 25
    assert default_count("test") == config.TEST_DEFAULT_COUNT == 10