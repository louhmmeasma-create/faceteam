"""Tests de l'interface Streamlit avec le moteur de test de Streamlit (AppTest).

La caméra et les modèles sont remplacés par de faux objets : aucun téléchargement.
"""
import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from src import config  # noqa: E402
from src.recognition.store import EmbeddingStore  # noqa: E402
from src.ui import web  # noqa: E402
from tests.helpers import make_people  # noqa: E402
from tests.test_live import FakeCapture  # noqa: E402
from tests.test_pipeline import FakeDetector, FakeEmbedder, detection  # noqa: E402


def _script(page="direct"):
    from src.ui import web as w
    w.main(page=page)


@pytest.fixture
def db(tmp_path, monkeypatch):
    names, vectors = make_people(["ID_01", "ID_02", "ID_03"], per_person=10, seed=7)
    splits = ["train"] * 7 + ["test"] * 3
    all_splits = splits * 3
    path = tmp_path / "db.faceteam"
    EmbeddingStore(names, vectors, all_splits).save(path)
    monkeypatch.setenv(web.ENV_DB, str(path))
    monkeypatch.chdir(tmp_path)
    return path, vectors


def _run(page="direct", timeout=30):
    return AppTest.from_function(_script, kwargs={"page": page}, default_timeout=timeout).run()


def test_missing_database_shows_a_helpful_error(tmp_path, monkeypatch):
    monkeypatch.setenv(web.ENV_DB, str(tmp_path / "absent.faceteam"))
    at = _run()
    assert not at.exception
    assert any("introuvable" in e.value for e in at.error)


def test_live_page_renders_with_kpis_roster_and_start_button(db):
    at = _run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "ARRÊTÉ" in html and "sur 3 attendus" in html and "ID_01" in html
    assert at.button(key="btn_start").label.strip().endswith("Démarrer le contrôle")
    assert any("Validation par l" in m.value for m in at.markdown)


def test_teacher_decision_changes_the_session(db):
    at = _run()
    session = at.session_state["session"]
    session.set_decision("ID_02", "Valider présent")
    at.run()
    assert not at.exception
    assert at.session_state["session"].present() == ["ID_02"]


def test_start_without_camera_shows_error_and_stops(db, monkeypatch):
    monkeypatch.setattr(web, "open_capture", lambda source: None)
    monkeypatch.setattr(web, "load_models", lambda: (FakeDetector([]), FakeEmbedder([])))
    at = _run()
    at.button(key="btn_start").click().run()
    assert not at.exception
    assert any("Impossible d'ouvrir" in e.value for e in at.error)
    assert at.session_state["running"] is False


def test_full_control_run_marks_the_recognized_student_present(db, monkeypatch):
    _, vectors = db
    monkeypatch.setenv(web.ENV_MAX_FRAMES, "6")
    monkeypatch.setattr(web, "open_capture", lambda source: FakeCapture())
    monkeypatch.setattr(web, "load_models", lambda: (FakeDetector([detection(50, 50, 200)]),
                                                     FakeEmbedder([vectors[0]])))
    at = _run()
    at.sidebar.toggle(key="liveness").set_value(False)
    at.button(key="btn_start").click().run()
    assert not at.exception
    session = at.session_state["session"]
    assert session.present() == ["ID_01"]
    assert at.session_state["running"] is False           # fin du flux : retour à l'état arrêté
    html = " ".join(m.value for m in at.markdown)
    assert "Présent" in html and "1 attendus" not in html


def test_spoof_attempt_is_blocked_and_counted(db, monkeypatch):
    _, vectors = db
    monkeypatch.setenv(web.ENV_MAX_FRAMES, "30")
    monkeypatch.setattr(web, "open_capture", lambda source: FakeCapture(textured=True))
    monkeypatch.setattr(web, "load_models", lambda: (FakeDetector([detection(50, 50, 200)]),
                                                     FakeEmbedder([vectors[0]])))
    at = _run()
    at.sidebar.slider(key="skip").set_value(1)
    at.button(key="btn_start").click().run()
    session = at.session_state["session"]
    assert session.present() == []                        # image fixe : refusée par l'anti-usurpation
    assert session.spoof_count >= 1


def test_data_page_shows_objectives_and_interactive_charts(db):
    at = _run("data")
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "Précision globale" in html and "Objectif" in html.replace("objectif", "Objectif")
    assert len(at.tabs) == 4
    assert not any("\U0001F300" <= ch <= "\U0001FAFF" for ch in html)       # aucun emoji


def test_clicking_a_curve_sets_the_threshold(db):
    at = _run("data")
    at.session_state["pending_threshold"] = 0.62                 # ce que fait un clic sur une courbe
    at.run()
    assert not at.exception
    assert at.sidebar.slider(key="threshold").value == pytest.approx(0.62)


def test_help_page_renders_without_database(tmp_path, monkeypatch):
    monkeypatch.setenv(web.ENV_DB, str(tmp_path / "absent.faceteam"))
    at = _run("help")
    assert not at.exception
    assert any("Faire un contrôle" in m.value for m in at.markdown)


def test_new_session_resets_attendance(db):
    at = _run()
    at.session_state["session"].set_decision("ID_01", "Valider présent")
    at.run()
    assert at.session_state["session"].present() == ["ID_01"]
    at.button(key="btn_reset").click().run()
    assert not at.exception
    assert at.session_state["session"].present() == []
