"""The popularity baseline: the most-rated films, the same for everyone.

It ranks films by how many training ratings they have. To predict a star rating (for
RMSE) it uses each film's average, pulled towards the overall average by
``prior_ratings`` imaginary ratings, so a film rated by few people stays near the middle.
The same pulled average gives the "top rated" film for users without history.
"""

from __future__ import annotations

import numpy as np

from movie_recommender.split import Split


class Popularity:
    """Film counts and pulled averages from the training ratings."""

    def __init__(self, prior_ratings: int) -> None:
        self.prior_ratings = prior_ratings

    def fit(self, split: Split) -> Popularity:
        train = split.train
        self.counts = np.bincount(train.i, minlength=split.n_items).astype(np.int64)
        sums = np.bincount(train.i, weights=train.rating, minlength=split.n_items)
        self.global_mean = float(train.rating.mean())
        self.average = (sums + self.prior_ratings * self.global_mean) / (
            self.counts + self.prior_ratings
        )
        return self

    def predict(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        """Predicted stars: the film's pulled average, whoever the user is."""
        return self.average[i]

    def scores(self, u: int) -> np.ndarray:
        """A score per film for ranking: the number of ratings."""
        return self.counts.astype(np.float64)

    def top_rated_scores(self) -> np.ndarray:
        """A score per film for "top rated": the pulled average."""
        return self.average
