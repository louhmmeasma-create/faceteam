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
    assert "ARRÊTÉ" in html and "sur 3 attendus" in html
    assert "Hafsa" in html and "ID_01" not in html          # les noms remplacent les identifiants
    assert at.button(key="btn_start").label.strip().endswith("Démarrer le contrôle")
    assert not any("Validation par l" in m.value for m in at.markdown)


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
    at.button(key="btn_start").click().run()
    session = at.session_state["session"]
    assert session.present() == []                        # image fixe : refusée par l'anti-usurpation
    assert session.spoof_count >= 1


def test_data_page_shows_objectives_and_two_charts(db):
    at = _run("data")
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert "Précision globale" in html and "Objectif" in html.replace("objectif", "Objectif")
    assert len(at.tabs) == 0                                  # page allégée : deux graphiques, pas d'onglets
    assert not any("\U0001F300" <= ch <= "\U0001FAFF" for ch in html)       # aucun emoji


def test_clicking_a_curve_sets_the_threshold(db):
    at = _run("data")
    at.session_state["pending_threshold"] = 0.62                 # ce que fait un clic sur une courbe
    at.run()
    assert not at.exception
    assert at.sidebar.slider(key="threshold").value == pytest.approx(0.62)


def test_sidebar_is_simple_and_has_no_video_file_option(db):
    at = _run("direct")
    assert not at.exception
    labels = [e.label for e in at.sidebar.expander]
    assert any("Reconnaissance" in x for x in labels)
    assert not any("Séance et base" in x or "Source vidéo" in x or "Noms des étudiantes" in x for x in labels)


def test_team_names_are_fixed():
    assert web.TEAM_NAMES == {"ID_01": "Hafsa", "ID_02": "Asma", "ID_03": "Safae",
                              "ID_04": "Nassima", "ID_05": "Hind", "ID_06": "Khadija"}
    assert web.team_identities()["ID_04"] == "Nassima"


def test_stopped_session_offers_csv_export_without_a_table(db):
    at = _run("direct")
    assert not at.exception
    assert not at.dataframe                                    # export CSV direct, sans tableau


def test_header_shows_page_title_and_session(db):
    at = _run("data")
    html = " ".join(m.value for m in at.markdown)
    assert "Visualisez et analysez les statistiques de présence." in html
    assert any("FaceTeam" in m.value for m in at.sidebar.markdown)         # logo + nom dans la barre latérale


def test_changing_an_option_shows_a_toast(db):
    at = _run("direct")
    assert not at.toast                                                   # rien à la première ouverture
    at.sidebar.slider(key="threshold").set_value(0.65).run()
    assert not at.exception
    assert any("Seuil de similarité" in t.value and "0.65" in t.value for t in at.toast)


def test_only_the_main_pages_exist():
    assert set(web._PAGES) == {"direct", "photo", "data"}
    assert not hasattr(web, "page_help")


def test_stopped_session_asks_the_teacher_to_confirm_attendance(db):
    at = _run("direct")
    assert not at.exception
    assert any("Confirmation de l" in m.value for m in at.markdown)
    assert len(at.radio) >= 1                                  # un choix par personne
    assert any("Confirmez d'abord" in c.value for c in at.caption)      # export verrouillé
    at.button(key="btn_confirm").click().run()
    assert not at.exception
    assert any("confirmée par l'enseignant" in s.value for s in at.success)
    assert any("Liste confirmée" in c.value for c in at.caption)        # export débloqué


def test_teacher_correction_updates_the_list_and_clears_the_confirmation(db):
    at = _run("direct")
    at.button(key="btn_confirm").click().run()
    first = at.radio[0]
    first.set_value("Valider présent").run()
    assert not at.exception
    assert not at.success                                      # il faut reconfirmer après une correction
    assert at.button(key="btn_confirm")
