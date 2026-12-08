"""Tests des blocs HTML de l'interface."""
from datetime import datetime

from src import config
from src.pipeline import FaceResult
from src.ui import dashboard as D
from src.ui import session as S


def face(name, score=0.8, liveness="live", size=100):
    return FaceResult((0, 0, size, size), name, score, liveness)


def session_with(*present):
    session = S.AttendanceSession(["ID_01", "ID_02"], clock=lambda: datetime(2026, 12, 6, 9, 0, 0))
    session.observe([face(p) for p in present])
    return session


def test_initials():
    assert D.initials("ID_03") == "03"
    assert D.initials("Nom Prénom") == "NP"
    assert D.initials("asma") == "A"
    assert D.initials("") == "?"


def test_describe_state_covers_each_situation():
    assert D.describe_state([])[0] == "idle"
    assert D.describe_state([face("ID_01", liveness="spoof")])[0] == "alert"
    assert D.describe_state([face("ID_01", liveness="blurry")])[0] == "warn"
    assert D.describe_state([face("ID_01", liveness="collecting")])[0] == "warn"
    assert D.describe_state([face(config.UNKNOWN_LABEL, 0.2)])[0] == "warn"
    kind, text = D.describe_state([face("ID_01", 0.91)], {"ID_01": "Nom Un"})
    assert kind == "ok" and "Nom Un" in text and "0.91" in text


def test_describe_state_uses_largest_face_as_main():
    kind, text = D.describe_state([face(config.UNKNOWN_LABEL, 0.2, size=40), face("ID_01", 0.9, size=200)])
    assert kind == "ok" and "+1 autre" in text


def test_kpis_show_counts_and_delay_objective():
    html = D.kpi_html(session_with("ID_01"))
    assert ">1<" in html and "sur 2 attendus" in html and "50%" in html
    assert "Objectif atteint" in html              # délai 0 s < 2 s
    assert "\n" not in html                        # une seule ligne : pas de bloc de code Markdown


def test_names_are_html_escaped():
    session = session_with("ID_01")
    html = D.roster_html(session, {"ID_01": "<script>alert(1)</script>"})
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_roster_shows_present_and_absent():
    html = D.roster_html(session_with("ID_01"))
    assert "Présent" in html and "Absent" in html and "non détecté" in html


def test_roster_marks_manual_decisions():
    session = session_with("ID_01")
    session.set_decision("ID_02", S.DECISION_PRESENT)
    session.set_decision("ID_01", S.DECISION_ABSENT)
    html = D.roster_html(session)
    assert "Présent (manuel)" in html and "refusé par l'enseignant" in html


def test_events_html_lists_latest_first():
    session = session_with("ID_01")
    html = D.events_html(session, {"ID_01": "Nom Un"})
    assert "Nom Un" in html and "reconnu" in html
    assert "Aucun événement" in D.events_html(S.AttendanceSession(["ID_01"]))


def test_hero_shows_live_state():
    assert "EN DIRECT" in D.hero_html("T", "S", True) and "ARRÊTÉ" in D.hero_html("T", "S", False)


def test_no_emoji_anywhere_in_the_html():
    """Cahier de style : des icônes SVG, jamais d'emoji."""
    import re
    emoji = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50\u2705\u274C\u26A0\u23F1\u2139]")
    session = session_with("ID_01")
    session.observe([face("ID_02", 0.9, "spoof"), face("inconnu", 0.1)])
    session.set_decision("ID_02", S.DECISION_PRESENT)
    chunks = [D.CSS, D.hero_html("T", "S", True), D.kpi_html(session), D.roster_html(session), D.events_html(session),
              D.empty_video_html(True), D.empty_video_html(False), D.banner_html("ok", "x"), D.banner_html("alert", "x"),
              D.objective_cards_html([("a", "target", "c-green", "1", "2", True, 0.5)]),
              D.stat_cards_html([("a", "users", "c-blue", 3, "d")])]
    for chunk in chunks:
        assert not emoji.search(chunk)
        assert "\n" not in chunk or chunk is D.CSS


def test_icons_render_as_inline_svg_and_unknown_icon_fails():
    import pytest
    from src.ui import icons
    svg = icons.icon("circle-check", 20)
    assert svg.startswith("<svg") and 'width="20"' in svg and "currentColor" in svg
    assert len(icons.names()) >= 15
    with pytest.raises(KeyError):
        icons.icon("n-existe-pas")


def test_objective_cards_show_state():
    html = D.objective_cards_html([("Précision", "target", "c-green", "95.0%", "> 90 %", True, 0.95),
                                  ("FAR", "shield-alert", "c-amber", "9.0%", "< 5 %", False, None),
                                  ("Délai", "timer", "c-violet", "à mesurer", "< 2 s", None, None)])
    assert "Atteint" in html and "Non atteint" in html and "à mesurer" in html
