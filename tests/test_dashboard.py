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


def test_kpis_show_the_three_essential_cards():
    html = D.kpi_html(session_with("ID_01"))
    assert ">1<" in html and "sur 2 attendus" in html and "50%" in html
    assert html.count('class="ft-card"') == 3      # seulement les trois cartes essentielles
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


def test_roster_waiting_state_and_filters():
    session = session_with("ID_01")
    running = D.roster_html(session, running=True)
    assert "En attente" in running and "Absent" not in running
    assert "En attente" not in D.roster_html(session, running=False)
    only_present = D.roster_html(session, status="Présents")
    assert "ID_01" in only_present and "ID_02" not in only_present
    only_absent = D.roster_html(session, status="Absents")
    assert "ID_02" in only_absent and "ID_01" not in only_absent


def test_roster_shows_names_not_identifiers():
    names = {"ID_01": "Hafsa", "ID_02": "Asma"}
    html = D.roster_html(session_with("ID_01"), names)
    assert "Hafsa" in html and "Asma" in html
    assert "ID_01" not in html and "ID_02" not in html


def test_roster_search_by_name_or_identifier():
    session = session_with("ID_01")
    names = {"ID_01": "Hafsa", "ID_02": "Asma"}
    assert "Asma" in D.roster_html(session, names, query="asm") and "Hafsa" not in D.roster_html(session, names, query="asm")
    assert "Hafsa" in D.roster_html(session, names, query="id_01")
    assert "Aucun étudiant ne correspond" in D.roster_html(session, names, query="zzz")


def test_brand_shows_the_name_and_the_logo_file_exists():
    html = D.brand_text_html()
    assert "FaceTeam" in html and "\n" not in html
    assert D.LOGO_PATH.is_file()                      # affiché avec st.image : toujours visible
    assert not any("\U0001F300" <= ch <= "\U0001FAFF" for ch in html + D.CSS)


def test_design_palette_is_in_the_css_for_both_themes():
    css = D.CSS.lower()
    for color in list(D.LIGHT.values()) + list(D.DARK.values()):
        assert color.lower() in css, color
    assert '[data-theme="dark"]' in D.CSS and "--bg:" in D.CSS and "280px" in D.CSS


def test_theme_button_and_script():
    hero = D.hero_html("T", "S", False)
    assert "ft-theme-btn" in hero and "ft-sun" in hero and "ft-moon" in hero and "\n" not in hero
    footer = D.sidebar_footer_html()
    assert "localStorage" in footer and "faceteam-theme" in footer and "FaceTeam" in footer


def test_ring_follows_the_theme():
    html = D.ring_html(0.5)
    assert "ft-ring-fg" in html and "#7E5473" not in html


def test_face_cards_escape_names_and_show_verdict():
    html = D.face_cards_html([("<b>x</b>", "ID_01", 0.91, True), ("Inconnu", "Inconnu", 0.2, False)])
    assert "<b>x</b>" not in html and "&lt;b&gt;" in html and "ID_01" not in html
    assert "Identité reconnue" in html and "Visage inconnu" in html and "\n" not in html


def test_page_header_has_title_session_and_state():
    html = D.hero_html("Données et évaluation", "Sous-titre", False, "Ma séance", now=datetime(2026, 12, 13, 22, 5))
    assert "Données et évaluation" in html and "13/12/2026" in html and "ARRÊTÉ" in html
    assert "Enseignant" not in html                                        # pas de pastille utilisateur


def test_logo_glows_without_fullscreen_button_and_waiting_is_not_yellow():
    assert "ft-glow" in D.CSS and "drop-shadow" in D.CSS                  # effet lumineux du logo
    assert "StyledFullScreenButton" in D.CSS and "stElementToolbar" in D.CSS   # plus de petit carré « plein écran »
    wait = [line for line in D.CSS.splitlines() if "ft-b-wait" in line or "ft-row.wait" in line]
    assert wait and not any("--warn" in line for line in wait)           # « En attente » n'est plus jaune
