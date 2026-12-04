"""Petites fonctions mathématiques : normalisation et similarité cosinus."""
import numpy as np


def as_matrix(embeddings):
    """Vérifie et retourne un tableau 2D float32 (n, dimension) ; accepte un tableau vide."""
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.size == 0:
        return matrix.reshape(0, matrix.shape[-1] if matrix.ndim == 2 else 0)
    if matrix.ndim != 2:
        raise ValueError("Les embeddings doivent former un tableau 2D (n visages, dimension).")
    return matrix


def l2_normalize(x, axis=-1, eps=1e-12):
    """Ramène chaque vecteur à une longueur de 1 (la similarité cosinus devient un produit scalaire)."""
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, eps)


def cosine_scores(matrix, vector):
    """Similarité cosinus entre `vector` et chaque ligne de `matrix` (déjà normalisées)."""
    return np.asarray(matrix, dtype=np.float32) @ np.asarray(vector, dtype=np.float32)
