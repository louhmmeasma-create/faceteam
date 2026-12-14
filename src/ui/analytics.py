"""Calculs pour les graphiques de l'interface (sans Streamlit).

Ces fonctions ne modifient ni `evaluate.py` ni le reste du projet : elles reprennent la même
logique (mêmes jeux « inscription » et « test », même reconnaisseur) pour exposer les scores
bruts, nécessaires aux histogrammes de distribution.
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.identities import display_name
from src.recognition.recognizer import FaceRecognizer


def score_distributions(store):
    """Scores de similarité des bonnes personnes (genuine) et des imposteurs.

    Imposteurs = photos du dossier `unknown` s'il existe, sinon les autres membres
    (même règle que `python -m src.evaluation.evaluate`).
    Retourne (genuine, impostors, source) ou None s'il manque des photos.
    """
    train = store.subset(splits=("train",), include_unknown=False)
    test = store.subset(splits=("test",), include_unknown=True)
    if len(train) == 0 or len(test) == 0:
        return None
    recognizer = FaceRecognizer(train.names, train.embeddings, threshold=config.MATCH_THRESHOLD)
    genuine, unknown_scores, member_scores = [], [], []
    for name, embedding in zip(test.names, test.embeddings):
        scores = recognizer.class_scores(embedding)
        if name == config.UNKNOWN_FOLDER:
            unknown_scores.append(max(scores.values()))
        elif name in scores:
            genuine.append(scores[name])
            others = [value for person, value in scores.items() if person != name]
            if others:
                member_scores.append(max(others))
    if unknown_scores:
        return np.array(genuine), np.array(unknown_scores), "photos d'inconnus"
    return np.array(genuine), np.array(member_scores), "autres membres"


def photo_counts(store, identities=None):
    """Nombre de photos d'inscription et de test par personne."""
    rows = []
    for person in store.people():
        rows.append({
            "Identifiant": person,
            "Étudiant": display_name(person, identities),
            "Inscription": int(((store.names == person) & (store.splits == "train")).sum()),
            "Test": int(((store.names == person) & (store.splits == "test")).sum()),
        })
    frame = pd.DataFrame(rows, columns=["Identifiant", "Étudiant", "Inscription", "Test"])
    frame["Conforme"] = [
        config.ENROLL_MIN <= a <= config.ENROLL_MAX and config.TEST_MIN <= b <= config.TEST_MAX
        for a, b in zip(frame["Inscription"], frame["Test"])
    ]
    return frame


def selected_values(event, name, field):
    """Valeurs sélectionnées par un clic sur un graphique Altair (liste vide si rien).

    `event` est ce que renvoie st.altair_chart(..., on_select="rerun") ; on accepte aussi un dict.
    """
    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, dict):
        selection = event.get("selection")
    if not selection:
        return []
    chosen = selection.get(name) if hasattr(selection, "get") else None
    if not chosen:
        return []
    values = []
    if isinstance(chosen, dict):                 # forme {champ: [valeurs]}
        raw = chosen.get(field, [])
        values = list(raw) if isinstance(raw, (list, tuple)) else [raw]
    else:                                        # forme [{champ: valeur}, ...]
        values = [item[field] for item in chosen if isinstance(item, dict) and field in item]
    return values


def selected_pair(event, name, field_a, field_b):
    """Couple (a, b) sélectionné (ex. cellule d'une matrice), ou None."""
    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, dict):
        selection = event.get("selection")
    chosen = selection.get(name) if selection and hasattr(selection, "get") else None
    if not chosen:
        return None
    if isinstance(chosen, dict):
        a, b = chosen.get(field_a), chosen.get(field_b)
        a = a[0] if isinstance(a, (list, tuple)) and a else a
        b = b[0] if isinstance(b, (list, tuple)) and b else b
        return (a, b) if a is not None and b is not None else None
    for item in chosen:
        if isinstance(item, dict) and field_a in item and field_b in item:
            return item[field_a], item[field_b]
    return None


# ----------------------------------------------------------------------------- noms des étudiantes
def save_identities(path, mapping):
    """Écrit data/identites.csv (identifiant,nom) à partir de {identifiant: nom}. Les noms vides sont ignorés.

    Le fichier est local et ignoré par Git ; il est écrit en UTF-8 avec BOM pour s'ouvrir bien dans Excel.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["identifiant", "nom"])
        for identifier, name in mapping.items():
            name = str(name or "").strip()
            if str(identifier).strip() and name:
                writer.writerow([str(identifier).strip().upper(), name])
    return path
