"""The temporal split, the numbering, and the popularity baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from movie_recommender.popularity import Popularity
from movie_recommender.split import temporal_split


def test_each_users_latest_ratings_are_the_test_set(ratings) -> None:
    split = temporal_split(ratings, 2)
    for user, rows in ratings.groupby("user"):
        latest = rows.sort_values(["timestamp", "item"]).tail(2)
        test = split.test[split.test.user == user]
        assert sorted(test.item) == sorted(latest.item)
        assert split.train[split.train.user == user].timestamp.max() <= test.timestamp.min()
    assert len(split.train) + len(split.test) == len(ratings)


def test_ratings_in_the_same_second_are_ordered_by_film(ratings) -> None:
    same_second = pd.DataFrame(
        {"user": [1, 1, 1], "item": [30, 10, 20], "rating": [4, 4, 4], "timestamp": [5, 5, 5]}
    )
    split = temporal_split(same_second, 1)
    assert split.test.item.tolist() == [30]


def test_a_user_with_too_few_ratings_keeps_them_for_training() -> None:
    few = pd.DataFrame({"user": [1, 1], "item": [1, 2], "rating": [3, 4], "timestamp": [1, 2]})
    split = temporal_split(few, 2)
    assert len(split.test) == 0 and len(split.train) == 2


def test_users_and_films_are_numbered_in_id_order(split) -> None:
    assert split.users.tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert np.all(split.items[split.train.i] == split.train.item)
    dense = split.dense_train()
    row = split.train.iloc[0]
    assert dense[row.u, row.i] == row.rating


def test_popularity_counts_and_pulls_averages_towards_the_mean(split) -> None:
    model = Popularity(prior_ratings=2).fit(split)
    i = int(np.searchsorted(split.items, 40))
    rows = split.train[split.train.i == i]
    assert model.counts[i] == len(rows)
    expected = (rows.rating.sum() + 2 * split.train.rating.mean()) / (len(rows) + 2)
    assert np.isclose(model.average[i], expected)
    assert np.all(model.predict(np.zeros(3, int), np.arange(3)) == model.average[:3])
