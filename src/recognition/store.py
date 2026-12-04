"""Base d'embeddings : noms, vecteurs et appartenance train/test.

Le fichier est un .npz (sans pickle) éventuellement chiffré avec Fernet.
"""
import io
from pathlib import Path

import numpy as np

from src import config, security
from src.recognition.similarity import as_matrix


class EmbeddingStore:
    def __init__(self, names, embeddings, splits):
        self.names = np.asarray(names, dtype=str)
        self.embeddings = as_matrix(embeddings)
        self.splits = np.asarray(splits, dtype=str)
        if not (len(self.names) == len(self.embeddings) == len(self.splits)):
            raise ValueError("names, embeddings et splits doivent avoir la même longueur.")

    def __len__(self):
        return len(self.names)

    def subset(self, splits=None, include_unknown=False):
        """Retourne un nouveau store filtré.

        splits : None (tout) ou un tuple comme ("train",) / ("test",).
        include_unknown : garder ou non les photos du dossier "unknown".
        """
        mask = np.ones(len(self), dtype=bool)
        if splits is not None:
            mask &= np.isin(self.splits, list(splits))
        if not include_unknown:
            mask &= self.names != config.UNKNOWN_FOLDER
        return EmbeddingStore(self.names[mask], self.embeddings[mask], self.splits[mask])

    def people(self):
        """Liste triée des personnes (sans le dossier "unknown")."""
        return sorted(set(self.names.tolist()) - {config.UNKNOWN_FOLDER})

    # ------------------------------------------------------------------ I/O
    def to_bytes(self):
        buffer = io.BytesIO()
        np.savez_compressed(
            buffer, names=self.names, embeddings=self.embeddings, splits=self.splits
        )
        return buffer.getvalue()

    @classmethod
    def from_bytes(cls, data):
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            return cls(archive["names"], archive["embeddings"], archive["splits"])

    def save(self, path=config.DB_PATH, key=None):
        """Sauvegarde la base ; chiffrée si une clé est fournie."""
        data = self.to_bytes()
        if key is not None:
            data = security.encrypt_bytes(data, key)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    @classmethod
    def load_or_exit(cls, path=config.DB_PATH):
        """Pour les commandes en ligne : charge la base (clé automatique) ou quitte avec un message clair."""
        path = Path(path)
        if not path.exists():
            raise SystemExit(f"Base introuvable : {path}\nLance d'abord :  python -m src.recognition.train")
        try:
            return cls.load(path, key=security.load_key())
        except (RuntimeError, ValueError) as exc:
            raise SystemExit(str(exc))

    @classmethod
    def load(cls, path=config.DB_PATH, key=None):
        """Charge la base ; la déchiffre automatiquement si elle est chiffrée."""
        data = Path(path).read_bytes()
        if not data.startswith(b"PK"):  # pas un .npz en clair -> fichier chiffré
            if key is None:
                raise RuntimeError(
                    "La base est chiffrée : fournis la clé (fichier secret.key "
                    "à la racine ou variable d'environnement FACETEAM_KEY)."
                )
            data = security.decrypt_bytes(data, key)
        return cls.from_bytes(data)
