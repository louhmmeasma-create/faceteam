"""Tests de la séance de contrôle (logique pure, sans Streamlit ni modèles)."""
import csv
import io
from datetime import datetime, timedelta

import pytest

from src import config
from src.pipeline import FaceResult
from src.ui import session as S


class Clock:
    def __init__(self):
        self.now = datetime(2026, 12, 6, 9, 0, 0)

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += timedelta(seconds=seconds)


def face(name, score=0.8, liveness="live"):
    return FaceResult((10, 10, 100, 100), name, score, liveness)


def new_session(members=("ID_01", "ID_02", "ID_03")):
    clock = Clock()
    return S.AttendanceSession(members, title="TP", clock=clock), clock


def test_confirmed_face_marks_present_once_and_keeps_best_score():
    session, clock = new_session()
    assert session.observe([face("ID_01", 0.70)]) == ["ID_01"]
    clock.advance(5)
    assert session.observe([face("ID_01", 0.90)]) == []          # déjà présent
    assert session.arrivals["ID_01"].score == 0.90
    assert session.arrivals["ID_01"].time == datetime(2026, 12, 6, 9, 0, 0)   # l'heure d'arrivée ne change pas
    assert session.summary() == {"present": 1, "absent": 2, "total": 3, "rate": pytest.approx(1 / 3)}


def test_unconfirmed_faces_do_not_count():
    session, _ = new_session()
    session.observe([face("ID_01", 0.9, "collecting"), face("ID_02", 0.9, "blurry"),
                     face(config.UNKNOWN_LABEL, 0.2, "disabled")])
    assert session.present() == []


def test_liveness_disabled_counts_as_confirmed():
    session, _ = new_session()
    session.observe([face("ID_02", 0.8, "disabled")])
    assert session.present() == ["ID_02"]


def test_spoof_is_counted_with_cooldown_and_never_marks_present():
    session, clock = new_session()
    session.observe([face("ID_01", 0.9, "spoof")])
    clock.advance(1)
    session.observe([face("ID_01", 0.9, "spoof")])               # trop proche : même alerte
    assert session.spoof_count == 1 and session.present() == []
    clock.advance(5)
    session.observe([face("ID_01", 0.9, "spoof")])
    assert session.spoof_count == 2


def test_unknown_faces_are_counted_with_cooldown():
    session, clock = new_session()
    session.observe([face(config.UNKNOWN_LABEL, 0.2)])
    session.observe([face(config.UNKNOWN_LABEL, 0.2)])
    assert session.unknown_count == 1
    clock.advance(10)
    session.observe([face(config.UNKNOWN_LABEL, 0.2)])
    assert session.unknown_count == 2


def test_recognition_delay_is_measured_from_first_sight():
    session, clock = new_session()
    session.observe([face("ID_01", 0.8, "collecting")])
    clock.advance(1.5)
    session.observe([face("ID_01", 0.8, "collecting")])
    clock.advance(0.5)
    session.observe([face("ID_01", 0.8, "live")])
    assert session.arrivals["ID_01"].delay_s == pytest.approx(2.0)
    assert session.mean_delay_s() == pytest.approx(2.0)


def test_delay_restarts_when_the_face_left_for_a_while():
    session, clock = new_session()
    session.observe([face("ID_01", 0.8, "collecting")])
    clock.advance(30)                                            # la personne est partie
    session.observe([])
    session.observe([face("ID_01", 0.8, "live")])
    assert session.arrivals["ID_01"].delay_s == pytest.approx(0.0)


def test_teacher_can_validate_an_undetected_student_and_reject_a_detected_one():
    session, clock = new_session()
    session.observe([face("ID_01")])
    clock.advance(60)
    session.set_decision("ID_02", S.DECISION_PRESENT)            # présent mais non détecté
    session.set_decision("ID_01", S.DECISION_ABSENT)             # reconnu à tort
    rows = {r["identifiant"]: r for r in session.rows()}
    assert rows["ID_02"]["present"] and rows["ID_02"]["source"] == S.SOURCE_MANUAL
    assert rows["ID_02"]["heure"] == "09:01:00"
    assert not rows["ID_01"]["present"] and rows["ID_01"]["source"] == S.SOURCE_MANUAL
    assert session.summary()["present"] == 1
    session.set_decision("ID_01", S.DECISION_AUTO)               # retour au résultat automatique
    assert session.is_present("ID_01")
    assert session.decision_label("ID_01") == S.DECISION_AUTO


def test_validating_a_detected_student_stays_automatic():
    session, _ = new_session()
    session.observe([face("ID_01")])
    session.set_decision("ID_01", S.DECISION_PRESENT)
    assert {r["identifiant"]: r for r in session.rows()}["ID_01"]["source"] == S.SOURCE_AUTO


def test_unknown_decision_is_rejected():
    session, _ = new_session()
    with pytest.raises(ValueError):
        session.set_decision("ID_01", "peut-être")


def test_unexpected_identifier_is_added_to_members():
    session, _ = new_session(["ID_01"])
    session.observe([face("ID_09")])
    assert "ID_09" in session.members and session.present() == ["ID_09"]


def test_csv_has_the_columns_asked_by_the_specification():
    session, clock = new_session()
    session.observe([face("ID_01", 0.8123)])
    clock.advance(600)
    session.finish()
    rows = list(csv.reader(io.StringIO(session.to_csv())))
    assert rows[0][:4] == ["date", "heure", "identifiant", "statut"]
    body = {r[2]: r for r in rows[1:]}
    assert body["ID_01"][:4] == ["2026-12-06", "09:00:00", "ID_01", "present"]
    assert body["ID_01"][4] == "0.812" and body["ID_01"][5] == "auto"
    assert body["ID_02"][:4] == ["2026-12-06", "09:10:00", "ID_02", "absent"]   # heure de clôture
    assert len(body) == 3


def test_csv_semicolon_and_excel_bom():
    session, _ = new_session()
    assert session.to_csv(";").splitlines()[0] == "date;heure;identifiant;statut;score;source"
    assert session.to_csv_bytes().startswith(b"\xef\xbb\xbf")


def test_save_writes_file_without_any_image_data(tmp_path):
    session, _ = new_session()
    session.observe([face("ID_01")])
    path = session.save(tmp_path)
    assert path.parent == tmp_path and path.name == "controle_20261206_090000.csv"
    assert "ID_01" in path.read_text(encoding="utf-8-sig")
    assert session.ended_at is not None


def test_timeline_counts_arrivals():
    session, clock = new_session()
    clock.advance(60)
    session.observe([face("ID_01")])
    clock.advance(60)
    session.observe([face("ID_02")])
    assert session.timeline() == [(0.0, 0), (1.0, 1), (2.0, 2)]
