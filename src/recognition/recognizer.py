"""Identification : comparer un embedding à ceux de la base et décider.

Contrat d'équipe :
    FaceRecognizer(names, embeddings).identify(embedding) -> (nom ou "Inconnu", score)

Règle de décision :
    1. pour chaque personne, on calcule son embedding MOYEN (moyenne de ses photos
       d'inscription, puis normalisation) ; score = similarité cosinus entre ce
       vecteur moyen et le visage observé ;
    2. on garde la personne au meilleur score ;
    3. si ce score est sous le seuil -> "Inconnu".

Les photos de test ne servent jamais à calculer la moyenne : from_store() ne prend
que le split "train" (les photos d'inscription) par défaut.
"""
import numpy as np

from src import config
from src.recognition.similarity import as_matrix, cosine_scores, l2_normalize


class FaceRecognizer:
    def __init__(self, names, embeddings, threshold=config.MATCH_THRESHOLD, top_k=None):
        # top_k est ignoré : l'embedding moyen l'a remplacé. Le paramètre est gardé
        # seulement pour ne pas casser evaluate.py et app.py ; à supprimer ensuite.
        self.names = np.asarray(names, dtype=str)
        matrix = as_matrix(embeddings)
        if len(matrix) != len(self.names):
            raise ValueError("names et embeddings doivent avoir la même longueur.")
        self.embeddings = l2_normalize(matrix)
        self.threshold = float(threshold)
        self.people = sorted(set(self.names.tolist()))
        # Un vecteur moyen normalisé par personne ("portrait-robot").
        self.centroids = np.vstack([
            l2_normalize(self.embeddings[self.names == person].mean(axis=0))
            for person in self.people
        ]) if self.people else np.zeros((0, matrix.shape[1] if matrix.ndim == 2 else 0))

    @classmethod
    def from_store(cls, store, splits=("train",), **kwargs):
        """Construit le recognizer depuis un EmbeddingStore (sans les "unknown").

        Par défaut, seules les photos d'inscription (split "train") servent à
        calculer les embeddings moyens.
        """
        subset = store.subset(splits=splits, include_unknown=False)
        return cls(subset.names, subset.embeddings, **kwargs)

    def class_scores(self, embedding):
        """Score de chaque personne connue : {nom: similarité avec son embedding moyen}."""
        if len(self.people) == 0:
            return {}
        similarities = cosine_scores(self.centroids, l2_normalize(embedding))
        return {person: float(score) for person, score in zip(self.people, similarities)}

    def identify(self, embedding):
        """Retourne (nom, score) ou (UNKNOWN_LABEL, meilleur score) si sous le seuil."""
        scores = self.class_scores(embedding)
        if not scores:
            return config.UNKNOWN_LABEL, 0.0
        name = max(scores, key=scores.get)
        score = scores[name]
        if score < self.threshold:
            return config.UNKNOWN_LABEL, score
        return name, score