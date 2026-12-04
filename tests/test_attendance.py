import csv
from datetime import datetime

from src.ui.attendance import AttendanceLog


def test_marks_once_per_day(tmp_path):
    log = AttendanceLog(tmp_path / "attendance.csv")
    now = datetime(2026, 12, 3, 9, 30, 0)
    assert log.mark("asma", 0.81, now=now) is True
    assert log.mark("asma", 0.85, now=now) is False          # déjà notée aujourd'hui
    assert log.mark("hind", 0.77, now=now) is True
    assert log.today(now=now) == ["asma", "hind"]

    with open(tmp_path / "attendance.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["nom"] for r in rows] == ["asma", "hind"]
    assert rows[0]["date"] == "2026-12-03" and rows[0]["heure"] == "09:30:00"
    assert rows[0]["score"] == "0.810"


def test_new_day_allows_new_entry(tmp_path):
    log = AttendanceLog(tmp_path / "attendance.csv")
    assert log.mark("asma", now=datetime(2026, 12, 3, 9, 0, 0))
    assert log.mark("asma", now=datetime(2026, 12, 4, 9, 0, 0))


def test_restart_does_not_duplicate_today(tmp_path):
    path = tmp_path / "attendance.csv"
    now = datetime(2026, 12, 3, 10, 0, 0)
    AttendanceLog(path).mark("safae", 0.9, now=now)
    restarted = AttendanceLog(path)                           # l'application a été relancée
    assert restarted.mark("safae", 0.9, now=now) is False
    assert restarted.mark("nassima", 0.9, now=now) is True
