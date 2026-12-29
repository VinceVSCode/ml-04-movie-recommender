"""Item-item filtering and the matrix factorization, including the checks in
docs/matrix_factorization.md."""

from __future__ import annotations

import numpy as np
import pandas as pd

from movie_recommender.item_item import ItemItem
from movie_recommender.matrix_factorization import MatrixFactorization, _solve_side
from movie_recommender.split import temporal_split


def test_films_liked_by_the_same_users_are_similar(split) -> None:
    model = ItemItem(neighbours=3, shrink=0).fit(split)
    comedy, other_comedy, drama = (int(np.searchsorted(split.items, f)) for f in (20, 30, 50))
    assert model.similarity[comedy, other_comedy] > model.similarity[comedy, drama]
    assert np.all(np.diag(model.similarity) == 0) and np.all(model.similarity >= 0)
    assert np.allclose(model.similarity, model.similarity.T)


def test_each_film_keeps_only_its_strongest_neighbours_for_ranking(split) -> None:
    model = ItemItem(neighbours=2, shrink=0).fit(split)
    assert np.all((model.top > 0).sum(axis=0) <= 2)


def test_a_prediction_without_similar_rated_films_is_the_users_average(split) -> None:
    model = ItemItem(neighbours=3, shrink=0).fit(split)
    model.similarity[:] = 0.0
    u = np.array([0, 3])
    predicted = model.predict(u, np.array([0, 1]))
    assert np.allclose(predicted, np.clip(model.user_mean[u], 1, 5))


def _mf(split, epochs=8, seed=42):
    return MatrixFactorization(3, epochs, 0.5, 0.1, seed).fit(split)


def test_als_objective_never_rises(split) -> None:
    history = np.array(_mf(split, epochs=10).history)
    assert np.all(np.diff(history) <= 1e-9 * history[:-1])


def test_user_step_matches_a_direct_ridge_solution() -> None:
    rng = np.random.default_rng(1)
    k, lam = 3, 0.7
    other_factors = rng.normal(size=(6, k))
    other = np.array([0, 2, 3, 5])
    target = rng.normal(size=4)
    factors, bias = np.zeros((1, k)), np.zeros(1)
    _solve_side([np.arange(4)], other, target, other_factors, factors, bias, lam)
    X = np.column_stack([np.ones(4), other_factors[other]])
    stacked_X = np.vstack([X, np.sqrt(lam) * np.eye(k + 1)])
    stacked_y = np.concatenate([target, np.zeros(k + 1)])
    w = np.linalg.lstsq(stacked_X, stacked_y, rcond=None)[0]
    assert np.allclose(bias[0], w[0]) and np.allclose(factors[0], w[1:])


def test_matrix_factorization_recovers_a_made_up_pattern() -> None:
    rng = np.random.default_rng(3)
    P, Q = rng.normal(size=(40, 2)), rng.normal(size=(30, 2))
    rows = [
        (u, i, float(np.clip(3 + P[u] @ Q[i], 1, 5)), t)
        for u in range(40)
        for t, i in enumerate(rng.choice(30, 20, replace=False))
    ]
    ratings = pd.DataFrame(rows, columns=["user", "item", "rating", "timestamp"])
    split = temporal_split(ratings, 3)
    model = MatrixFactorization(2, 15, 0.1, 0.1, 0).fit(split)
    test = split.test
    error = model.rmse(test.u.to_numpy(), test.i.to_numpy(), test.rating.to_numpy())
    spread = float(test.rating.std())
    assert error < 0.5 * spread


def test_matrix_factorization_is_reproducible(split) -> None:
    a, b = _mf(split), _mf(split)
    assert np.array_equal(a.P, b.P) and np.array_equal(a.Q, b.Q)
    assert not np.array_equal(a.P, _mf(split, seed=7).P)
