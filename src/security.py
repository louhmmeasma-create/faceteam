"""Chiffrement de la base d'embeddings (Fernet / AES).

Les embeddings sont dérivés de données biométriques : on peut les chiffrer au
repos. La clé vit dans `secret.key` (ignoré par Git) ou dans la variable
d'environnement FACETEAM_KEY. Elle se partage dans l'équipe par un canal privé,
jamais sur GitHub.
"""
import os
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

from src import config

ENV_VAR = "FACETEAM_KEY"


def generate_key(path=config.SECRET_KEY_PATH):
    """Crée une nouvelle clé, l'écrit dans `path` et la retourne."""
    key = Fernet.generate_key()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(key)
    return key


def load_key(path=config.SECRET_KEY_PATH):
    """Retourne la clé (variable d'environnement, puis fichier) ou None."""
    env_key = os.environ.get(ENV_VAR)
    if env_key:
        return env_key.strip().encode()
    path = Path(path)
    if path.exists():
        return path.read_bytes().strip()
    return None


def encrypt_bytes(data, key):
    return Fernet(key).encrypt(data)


def decrypt_bytes(token, key):
    try:
        return Fernet(key).decrypt(token)
    except InvalidToken as exc:
        raise ValueError("Mauvaise clé de chiffrement ou fichier corrompu.") from exc
