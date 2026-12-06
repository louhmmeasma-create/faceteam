"""Fusion des bases d'embeddings de chaque membre en une seule base commune.

Pourquoi : les photos sont des données biométriques. Chacune lance `train` chez
elle, sur ses propres photos, et ne partage que son fichier d'embeddings
(des vecteurs de nombres, pas des images). Aucune photo ne circule dans l'équipe.

Usage :
    # 1. Chez chaque membre (seul son dossier data/raw/<ID>/ est présent) :
    python -m src.recognition.train --out data/embeddings/<ID>.faceteam --encrypt

    # 2. Chez la personne qui fusionne (fichiers récupérés dans data/embeddings/) :
    python -m src.recognition.merge --encrypt
        -> sans argument : prend tous les data/embeddings/*.faceteam, sauf db.faceteam
    python -m src.recognition.merge data/embeddings/ID_01.faceteam data/embeddings/ID_02.faceteam ...
    python -m src.recognition.merge data/embeddings/*.faceteam --encrypt

Les fichiers chiffrés sont lus avec la clé de l'équipe (secret.key ou FACETEAM_KEY) :
toute l'équipe doit donc utiliser la même clé.
"""
import argparse
import glob
from pathlib import Path

import numpy as np

from src import config, security
from src.recognition.store import EmbeddingStore


def merge_stores(stores, sources=None):
    """Fusionne plusieurs EmbeddingStore en un seul.

    Refuse qu'une même personne apparaisse dans deux fichiers différents
    (sinon ses photos de test pourraient aussi se retrouver en entraînement).
    """
    stores = list(stores)
    if not stores:
        raise ValueError("Aucune base à fusionner.")
    sources = list(sources) if sources is not None else [f"base {i + 1}" for i in range(len(stores))]

    owner = {}
    for store, source in zip(stores, sources):
        for person in sorted(set(store.names.tolist())):
            if person in owner:
                raise ValueError(
                    f"'{person}' est présente dans {owner[person]} et dans {source} : "
                    "chaque personne ne doit apparaître que dans un seul fichier."
                )
            owner[person] = source

    non_empty = [s for s in stores if len(s)]
    dims = {s.embeddings.shape[1] for s in non_empty}
    if len(dims) > 1:
        raise ValueError(f"Dimensions d'embeddings incompatibles : {sorted(dims)}.")
    dim = dims.pop() if dims else 0

    if not non_empty:
        return EmbeddingStore([], np.zeros((0, dim), dtype=np.float32), [])
    return EmbeddingStore(
        np.concatenate([s.names for s in non_empty]),
        np.vstack([s.embeddings for s in non_empty]),
        np.concatenate([s.splits for s in non_empty]),
    )


def expand_inputs(patterns):
    """Développe les motifs (*.faceteam) : PowerShell ne le fait pas tout seul."""
    paths = []
    for pattern in patterns:
        matches = sorted(glob.glob(str(pattern)))
        if matches:
            paths.extend(Path(m) for m in matches)
        else:
            paths.append(Path(pattern))   # gardé tel quel : signalé plus loin s'il n'existe pas
    return paths


def default_inputs(embeddings_dir=config.EMBEDDINGS_DIR, out=None):
    """Tous les *.faceteam du dossier, sauf la base finale (db.faceteam) et le fichier de sortie."""
    out = Path(out).resolve() if out is not None else None
    paths = []
    for path in sorted(Path(embeddings_dir).glob("*.faceteam")):
        if path.name == config.DB_PATH.name or (out is not None and path.resolve() == out):
            continue
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description="Fusionne les bases d'embeddings de l'équipe.")
    parser.add_argument("inputs", nargs="*",
                        help="fichiers .faceteam à fusionner (motifs * acceptés). "
                             "Sans argument : tous ceux de data/embeddings/ sauf db.faceteam")
    parser.add_argument("--out", type=Path, default=config.DB_PATH)
    parser.add_argument("--encrypt", action="store_true", help="chiffre la base fusionnée avec secret.key")
    args = parser.parse_args()

    out = args.out.resolve()
    if args.inputs:
        inputs = [p for p in expand_inputs(args.inputs) if p.resolve() != out]
    else:
        inputs = default_inputs(config.EMBEDDINGS_DIR, out)
        if not inputs:
            raise SystemExit(f"Aucun fichier .faceteam à fusionner dans {config.EMBEDDINGS_DIR} "
                             f"(hors {config.DB_PATH.name}).")
    missing = [str(p) for p in inputs if not p.exists()]
    if missing:
        raise SystemExit(f"Fichier(s) introuvable(s) : {', '.join(missing)}")
    if not inputs:
        raise SystemExit("Aucun fichier à fusionner.")

    stores = [EmbeddingStore.load_or_exit(p) for p in inputs]
    try:
        merged = merge_stores(stores, sources=[p.name for p in inputs])
    except ValueError as exc:
        raise SystemExit(str(exc))

    print("Fusion :")
    for path, store in zip(inputs, stores):
        print(f"  {path.name:<25} {len(store):>4} visages  ({', '.join(sorted(set(store.names.tolist())))})")

    absent = [m for m in config.TEAM if m not in set(merged.names.tolist())]
    if absent:
        print(f"Attention : aucune donnée pour : {', '.join(absent)}")

    key = None
    if args.encrypt:
        key = security.load_key() or security.generate_key()
        print(f"Base chiffrée (clé : {config.SECRET_KEY_PATH.name}, à partager en privé, pas sur Git).")
    merged.save(args.out, key=key)
    print(f"\nBase fusionnée : {args.out}  ({len(merged)} visages, {len(merged.people())} personnes)")


if __name__ == "__main__":
    main()