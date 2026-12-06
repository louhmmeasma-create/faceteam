"""Outils de test : faux embeddings synthétiques (pas besoin des vrais modèles)."""
import numpy as np

from src import config
from src.recognition.similarity import l2_normalize


def make_people(names, per_person=12, dim=config.EMBEDDING_DIM, noise=0.15, seed=0):
    """Crée des "personnes" synthétiques : un centre aléatoire + du bruit autour.

    Retourne (names_list, embeddings) avec embeddings normalisés.
    """
    rng = np.random.default_rng(seed)
    all_names, all_vectors = [], []
    for name in names:
        center = rng.normal(size=dim)
        center /= np.linalg.norm(center)
        vectors = center + noise * rng.normal(size=(per_person, dim)) / np.sqrt(dim) * 4
        all_names.extend([name] * per_person)
        all_vectors.append(vectors)
    return all_names, l2_normalize(np.vstack(all_vectors))
