from src import config
from src.identities import display_name, load_identities


def test_missing_file_gives_empty_mapping(tmp_path):
    assert load_identities(tmp_path / "absent.csv") == {}


def test_load_identities_reads_id_and_name(tmp_path):
    path = tmp_path / "identites.csv"
    path.write_text("identifiant,nom\nID_01,Nom Un\nid_02, Nom Deux \n,sans id\nID_03,\n", encoding="utf-8")
    assert load_identities(path) == {"ID_01": "Nom Un", "ID_02": "Nom Deux"}


def test_load_identities_accepts_excel_bom(tmp_path):
    path = tmp_path / "identites.csv"
    path.write_text("identifiant,nom\nID_01,Nom Un\n", encoding="utf-8-sig")
    assert load_identities(path) == {"ID_01": "Nom Un"}


def test_display_name_uses_name_when_known():
    assert display_name("ID_01", {"ID_01": "Nom Un"}) == "Nom Un"


def test_display_name_falls_back_to_identifier():
    assert display_name("ID_02", {"ID_01": "Nom Un"}) == "ID_02"
    assert display_name("ID_02", None) == "ID_02"
    assert display_name("ID_02", {}) == "ID_02"


def test_display_name_keeps_unknown_label():
    assert display_name(config.UNKNOWN_LABEL, {"ID_01": "Nom Un"}) == config.UNKNOWN_LABEL