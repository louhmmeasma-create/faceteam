"""Lien identifiant -> nom, lu dans un fichier LOCAL (data/identites.csv, ignoré par Git).

Le dépôt ne contient que des identifiants anonymes (ID_01, ID_02...). Le fichier
data/identites.csv sert uniquement à afficher les noms sur l'ordinateur de celle qui
l'a créé. Format :

    identifiant,nom
    ID_01,<nom affiché>

Sans ce fichier, on affiche simplement l'identifiant.
"""
import csv
from pathlib import Path

from src import config


def load_identities(path=config.IDENTITIES_CSV):
    """Retourne {identifiant: nom}. Dictionnaire vide si le fichier n'existe pas."""
    path = Path(path)
    if not path.is_file():
        return {}
    identities = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:   # utf-8-sig : fichiers enregistrés par Excel
        for row in csv.DictReader(handle):
            identifier = (row.get("identifiant") or "").strip().upper()
            name = (row.get("nom") or "").strip()
            if identifier and name:
                identities[identifier] = name
    return identities


def display_name(identifier, identities=None):
    """Nom à afficher : le nom s'il est connu, sinon l'identifiant tel quel."""
    if not identities:
        return identifier
    return identities.get(str(identifier).upper(), identifier)