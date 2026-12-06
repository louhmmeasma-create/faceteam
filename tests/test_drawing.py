from types import SimpleNamespace

from src import config
from src.ui.drawing import GREEN, RED, ascii_text, describe


def fake_result(name="ID_01", known=True, liveness="live", score=0.81, motion=None):
    return SimpleNamespace(name=name, known=known, liveness=liveness, score=score, motion=motion)


def test_describe_shows_identifier_without_identities():
    text, color = describe(fake_result())
    assert text == "ID_01 (0.81)" and color == GREEN


def test_describe_shows_name_when_identity_is_known():
    text, _ = describe(fake_result(), identities={"ID_01": "Nom Un"})
    assert text == "Nom Un (0.81)"


def test_describe_removes_accents_for_opencv():
    text, _ = describe(fake_result(), identities={"ID_01": "Hélène"})
    assert text == "Helene (0.81)"


def test_describe_unknown_and_spoof():
    text, color = describe(fake_result(known=False, name=config.UNKNOWN_LABEL))
    assert text.startswith(config.UNKNOWN_LABEL) and color == RED
    assert describe(fake_result(liveness="spoof"))[0] == "Photo/ecran suspect"


def test_ascii_text():
    assert ascii_text("Zoë Ça") == "Zoe Ca"