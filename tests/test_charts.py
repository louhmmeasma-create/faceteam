"""Tests des graphiques Altair et des calculs associés (sans navigateur)."""
import json

import numpy as np
import pytest

pytest.importorskip("altair")

from src import config  # noqa: E402
from src.evaluation.evaluate import evaluate  # noqa: E402
from src.recognition.store import EmbeddingStore  # noqa: E402
from src.ui import analytics, charts  # noqa: E402
from tests.helpers import make_people  # noqa: E402


@pytest.fixture(scope="module")
def store():
    names, vectors = make_people(["ID_01", "ID_02", "ID_03"], per_person=10, seed=3)
    unknown_names, unknown_vectors = make_people([config.UNKNOWN_FOLDER], per_person=6, seed=99)
    all_names = list(names) + list(unknown_names)
    splits = (["train"] * 7 + ["test"] * 3) * 3 + ["test"] * 6
    return EmbeddingStore(all_names, np.vstack([vectors, unknown_vectors]), splits)


@pytest.fixture(scope="module")
def result(store):
    return evaluate(store, 0.5)


def test_every_chart_builds_a_valid_vega_lite_spec(store, result):
    genuine, impostors, source = analytics.score_distributions(store)
    built = [
        charts.threshold_chart(result, 0.5), charts.roc_chart(result, 0.5),
        charts.confusion_chart(result["confusion"], result["labels"]),
        charts.score_chart(genuine, impostors, 0.5, source),
        charts.presence_donut(3, 2), charts.presence_donut(0, 0),
        charts.arrivals_chart([(0.0, 0), (1.0, 1)]), charts.photos_chart(analytics.photo_counts(store)),
    ]
    for chart in built:
        spec = chart.to_dict()                    # lève une erreur si le schéma est invalide
        assert "$schema" in spec


def test_clickable_charts_declare_the_pick_selection(store, result):
    for chart in (charts.threshold_chart(result, 0.5), charts.roc_chart(result, 0.5),
                  charts.confusion_chart(result["confusion"], result["labels"]),
                  charts.photos_chart(analytics.photo_counts(store))):
        assert f'"name": "{charts.PICK}"' in json.dumps(chart.to_dict())


def test_curves_are_limited_to_the_roc_range(result):
    spec = charts.threshold_chart(result, 0.5).to_dict()
    seuils = [row["Seuil"] for rows in spec["datasets"].values() for row in rows if "Courbe" in row]
    assert min(seuils) >= 0.30 - 1e-9 and max(seuils) <= 0.80 + 1e-9


def test_score_distributions_separate_genuine_from_impostors(store):
    genuine, impostors, source = analytics.score_distributions(store)
    assert source == "photos d'inconnus" and len(genuine) == 9 and len(impostors) == 6
    assert genuine.mean() > impostors.mean()


def test_score_distributions_need_train_and_test():
    names, vectors = make_people(["ID_01"], per_person=4, seed=1)
    assert analytics.score_distributions(EmbeddingStore(names, vectors, ["train"] * 4)) is None


def test_photo_counts_flags_out_of_target_people(store):
    counts = analytics.photo_counts(store, {"ID_01": "Nom Un"})
    assert list(counts["Étudiant"])[0] == "Nom Un"
    assert list(counts["Inscription"]) == [7, 7, 7] and not counts["Conforme"].any()


def test_selected_values_reads_every_streamlit_event_shape():
    assert analytics.selected_values({"selection": {"pick": [{"Seuil": 0.55}]}}, "pick", "Seuil") == [0.55]
    assert analytics.selected_values({"selection": {"pick": {"Seuil": [0.4]}}}, "pick", "Seuil") == [0.4]
    assert analytics.selected_values({"selection": {"pick": []}}, "pick", "Seuil") == []
    assert analytics.selected_values({"selection": {}}, "pick", "Seuil") == []
    assert analytics.selected_values(None, "pick", "Seuil") == []

    class Event:
        selection = {"pick": [{"Seuil": 0.7}]}
    assert analytics.selected_values(Event(), "pick", "Seuil") == [0.7]


def test_selected_pair_for_matrix_cells():
    event = {"selection": {"pick": [{"Réel": "ID_01", "Prédit": "ID_02"}]}}
    assert analytics.selected_pair(event, "pick", "Réel", "Prédit") == ("ID_01", "ID_02")
    assert analytics.selected_pair({"selection": {"pick": []}}, "pick", "Réel", "Prédit") is None


def test_identities_roundtrip_with_accents(tmp_path):
    from src.identities import load_identities
    path = analytics.save_identities(tmp_path / "data" / "identites.csv", {"id_02": "Asma", "ID_01": "Hélène", "ID_03": "  "})
    assert load_identities(path) == {"ID_02": "Asma", "ID_01": "Hélène"}    # nom vide ignoré, identifiant en majuscules


def test_arrivals_by_person_chart_shows_present_and_absent_even_with_one_arrival():
    rows = [("Asma", 48.0, "11:50:34"), ("Hafsa", None, ""), ("Safae", None, "")]
    spec = charts.arrivals_by_person_chart(rows).to_dict()
    assert spec["layer"]
    only_absent = charts.arrivals_by_person_chart([("Hafsa", None, "")]).to_dict()
    assert only_absent["layer"]
    long = charts.arrivals_by_person_chart([("Asma", 600.0, "12:00:00")]).to_dict()
    assert "Minutes" in str(long)
