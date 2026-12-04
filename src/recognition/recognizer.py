"""Identification : comparer un embedding à ceux de la base et décider.

Contrat d'équipe :
    FaceRecognizer(names, embeddings).identify(embedding) -> (nom ou "Inconnu", score)

Règle de décision :
    1. pour chaque personne, score = similarité cosinus de sa (ou ses `top_k`)
       meilleure(s) photo(s) avec le visage observé ;
    2. on garde la personne au meilleur score ;
    3. si ce score est sous le seuil -> "Inconnu".
"""
import numpy as np

from src import config
from src.recognition.similarity import as_matrix, cosine_scores, l2_normalize


class FaceRecognizer:
    def __init__(self, names, embeddings, threshold=config.MATCH_THRESHOLD, top_k=config.TOP_K):
        self.names = np.asarray(names, dtype=str)
        matrix = as_matrix(embeddings)
        if len(matrix) != len(self.names):
            raise ValueError("names et embeddings doivent avoir la même longueur.")
        self.embeddings = l2_normalize(matrix)
        self.threshold = float(threshold)
        self.top_k = max(1, int(top_k))
        self._indices = {
            person: np.flatnonzero(self.names == person) for person in sorted(set(self.names.tolist()))
        }

    @classmethod
    def from_store(cls, store, splits=None, **kwargs):
        """Construit le recognizer depuis un EmbeddingStore (sans les "unknown")."""
        subset = store.subset(splits=splits, include_unknown=False)
        return cls(subset.names, subset.embeddings, **kwargs)

    def class_scores(self, embedding):
        """Score de chaque personne connue : {nom: similarité}."""
        if len(self.names) == 0:
            return {}
        similarities = cosine_scores(self.embeddings, l2_normalize(embedding))
        scores = {}
        for person, idx in self._indices.items():
            best = np.sort(similarities[idx])[::-1][: self.top_k]
            scores[person] = float(best.mean())
        return scores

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
