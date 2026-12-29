"""The measures, checked by hand, and the results files."""

from __future__ import annotations

import json
import math

import pytest

from movie_recommender.evaluate import evaluate_lists, ndcg_at_k, precision_at_k, rmse
from movie_recommender.reports import write_reports


def test_precision_counts_liked_films_in_the_top_k() -> None:
    assert precision_at_k([1, 2, 3, 4], {2, 4, 9}, 4) == 0.5
    assert precision_at_k([1, 2], set(), 2) == 0.0


def test_ndcg_rewards_liked_films_near_the_top() -> None:
    liked = {7}
    assert ndcg_at_k([7, 1, 2], liked, 3) == 1.0
    assert ndcg_at_k([1, 2, 7], liked, 3) == pytest.approx(1 / math.log2(4))
    both = ndcg_at_k([7, 1, 8], {7, 8}, 3)
    assert both == pytest.approx((1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3)))


def test_rmse() -> None:
    assert rmse([3.0, 5.0], [4.0, 4.0]) == 1.0


def test_lists_are_evaluated_for_users_with_a_liked_test_film(recommender, split) -> None:
    results, users = evaluate_lists(recommender, split, relevant_stars=4, k=3)
    assert users == (split.test.rating >= 4).groupby(split.test.u).any().sum()
    for name in ("popularity", "item-item", "matrix factorization", "combined list"):
        assert 0 <= results[name]["precision_at_k"] <= 1
        assert 0 <= results[name]["ndcg_at_k"] <= 1
    assert 0 <= results["explorer"]["hit_rate"] <= 1


def test_the_results_files_are_written(tmp_path) -> None:
    row = {"precision_at_k": 0.1, "ndcg_at_k": 0.2}
    metrics = {
        "models": {
            "popularity": {**row, "rmse": 1.0},
            "item-item": {**row, "rmse": 0.9},
            "matrix factorization": {**row, "rmse": 0.8},
            "combined list": row,
            "explorer": {"hit_rate": 0.05},
        },
        "users_evaluated": 10,
        "seconds": {"train": 1.0, "evaluate": 2.0},
        "settings": {"top_k": 10, "test_per_user": 10, "relevant_stars": 4},
    }
    json_path, md_path, figure_path = write_reports(metrics, tmp_path)
    assert json.loads(json_path.read_text())["users_evaluated"] == 10
    text = md_path.read_text()
    assert "| Matrix factorization | 0.8000 | 0.1000 | 0.2000 |" in text
    assert figure_path.stat().st_size > 1000
