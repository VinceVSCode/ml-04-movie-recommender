"""Item-item collaborative filtering: "people who rated this film like you did also rated...".

1. Each user's ratings are centred on that user's own average, so a generous rater's 4
   and a strict rater's 4 mean what they mean to each of them.
2. Two films are similar when the same users rated them both above (or both below) their
   own averages: the cosine of the two films' columns of centred ratings. A similarity
   seen by few shared users is shrunk towards 0 (``n / (n + shrink)``).
3. Predicted stars for a user and a film: among the films the user rated, the
   ``neighbours`` most similar to it; the prediction is the user's average plus the
   similarity-weighted mean of how far above their average they rated those films.
4. Ranking every film for a user uses each film's own ``neighbours`` most similar films
   instead (computed once for all users): the score is the similarity-weighted sum of the
   user's centred ratings of them, so a film backed by several liked films ranks above one
   backed by a single film.
"""

from __future__ import annotations

import numpy as np

from movie_recommender.split import Split


class ItemItem:
    def __init__(self, neighbours: int, shrink: int) -> None:
        self.neighbours = neighbours
        self.shrink = shrink

    def fit(self, split: Split) -> ItemItem:
        ratings = split.dense_train()
        rated = (ratings > 0).astype(np.float32)
        counts = rated.sum(axis=1)
        self.user_mean = np.divide(
            ratings.sum(axis=1), counts, out=np.zeros_like(counts), where=counts > 0
        )
        centred = (ratings - self.user_mean[:, None]) * rated
        # Cosine similarity of the films' centred columns.
        dot = centred.T @ centred
        norms = np.sqrt(np.diag(dot))
        similarity = dot / np.maximum(np.outer(norms, norms), 1e-9)
        shared = rated.T @ rated
        # n / (n + shrink); films no user rated together get 0.
        similarity *= np.divide(
            shared, shared + self.shrink, out=np.zeros_like(shared), where=shared > 0
        )
        np.fill_diagonal(similarity, 0.0)
        similarity[similarity < 0] = 0.0
        self.similarity = similarity.astype(np.float32)
        self._centred = centred
        self._rated_items = [np.flatnonzero(row) for row in rated]
        # For ranking: each film's strongest neighbours only (columns: the film scored).
        top = self.similarity.copy()
        k = min(self.neighbours, top.shape[0] - 1)
        if k < top.shape[0] - 1:
            weakest = np.argpartition(top, -k, axis=0)[:-k]
            np.put_along_axis(top, weakest, 0.0, axis=0)
        self.top = top
        return self

    def predict(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        """Predicted stars; with no similar rated film, the user's own average."""
        predictions = np.empty(len(u), dtype=np.float64)
        for n, (user, item) in enumerate(zip(u, i, strict=True)):
            rated = self._rated_items[user]
            similar = self.similarity[rated, item]
            if len(rated) > self.neighbours:
                keep = np.argpartition(similar, -self.neighbours)[-self.neighbours :]
                rated, similar = rated[keep], similar[keep]
            total = similar.sum()
            offset = similar @ self._centred[user, rated] / total if total > 0 else 0.0
            predictions[n] = self.user_mean[user] + offset
        return np.clip(predictions, 1.0, 5.0)

    def scores(self, u: int) -> np.ndarray:
        """A score per film for ranking: the similarity-weighted sum of centred ratings."""
        return (self._centred[u] @ self.top).astype(np.float64)

    def similar_to(self, i: int, among: np.ndarray) -> np.ndarray:
        """How similar each film in ``among`` is to film ``i``."""
        return self.similarity[among, i]
