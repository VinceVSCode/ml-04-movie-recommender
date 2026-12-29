"""A tiny made-up dataset, so the tests run in seconds and download nothing.

Fourteen films and seven users. Users 1 to 3 like comedies, users 4 to 6 like dramas;
they have all rated the two most popular films. User 7 has rated every film, so six of
them are known to the models but unwatched by users 1 to 6. Timestamps grow per user.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from movie_recommender.config import Settings
from movie_recommender.item_item import ItemItem
from movie_recommender.matrix_factorization import MatrixFactorization
from movie_recommender.popularity import Popularity
from movie_recommender.recommender import Recommender
from movie_recommender.split import Split, temporal_split

MOVIES = pd.DataFrame(
    {
        "item": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140],
        "title": [f"Film {n} (2000)" for n in range(1, 15)],
        "year": [2000] * 14,
        "genres": [
            ["Comedy"],
            ["Comedy"],
            ["Comedy", "Romance"],
            ["Drama"],
            ["Drama"],
            ["Drama", "Thriller"],
            ["Action"],
            ["Comedy", "Drama"],
            ["Comedy"],
            ["Comedy"],
            ["Drama"],
            ["Drama"],
            ["Comedy", "Romance"],
            ["Drama", "Thriller"],
        ],
    }
)


def _ratings() -> pd.DataFrame:
    rows = []
    likes = {
        1: [10, 20, 30, 80],
        2: [10, 20, 30, 70],
        3: [10, 30, 80, 70],
        4: [40, 50, 60, 80],
        5: [40, 50, 60, 70],
        6: [40, 60, 80, 70],
    }
    for user, liked in likes.items():
        films = [10, 40, *[f for f in liked if f not in (10, 40)]]
        for t, item in enumerate(films):
            stars = 5 if item in liked else 2
            rows.append((user, item, stars, 1000 * user + t))
    for t, item in enumerate(MOVIES["item"]):
        rows.append((7, int(item), 3 + t % 3, 7000 + t))
    return pd.DataFrame(rows, columns=["user", "item", "rating", "timestamp"]).astype(
        {"user": "int32", "item": "int32", "rating": "int8", "timestamp": "int64"}
    )


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        root=tmp_path,
        test_per_user=1,
        prior_ratings=2,
        neighbours=3,
        shrink=1,
        factors=3,
        epochs=8,
        regularization=0.5,
        slots_popularity=1,
        slots_item_item=1,
        slots_matrix_factorization=1,
        slots_explorer=2,
        explorer_popular_share=0.25,
    )


@pytest.fixture
def ratings() -> pd.DataFrame:
    return _ratings()


@pytest.fixture
def split(ratings, settings) -> Split:
    return temporal_split(ratings, settings.test_per_user)


@pytest.fixture
def recommender(split, settings) -> Recommender:
    pop = Popularity(settings.prior_ratings).fit(split)
    ii = ItemItem(settings.neighbours, settings.shrink).fit(split)
    mf = MatrixFactorization(
        settings.factors,
        settings.epochs,
        settings.regularization,
        settings.init_scale,
        settings.seed,
    ).fit(split)
    return Recommender.from_models(split, MOVIES, pop, ii, mf, settings)


def rng() -> np.random.Generator:
    return np.random.default_rng(0)
