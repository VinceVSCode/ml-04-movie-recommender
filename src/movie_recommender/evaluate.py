"""The measures: RMSE for predicted stars, Precision@10 and NDCG@10 for the lists.

A test film counts as liked (relevant) when the user gave it ``relevant_stars`` (4) or
more. Users with no liked test film are left out of the ranking measures, since no list
could score for them. Every list excludes the films the user rated in training.

- Precision@k: the share of the k suggested films that the user liked.
- NDCG@k: like Precision@k, but a liked film counts more near the top of the list
  (1 / log2(position + 1)), divided by the best score possible for that user.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from movie_recommender.recommender import Recommender
from movie_recommender.split import Split

RANKED_MODELS = ("popularity", "item-item", "matrix factorization")


def precision_at_k(suggested: Sequence[int], liked: set[int], k: int) -> float:
    return sum(1 for item in suggested[:k] if item in liked) / k


def ndcg_at_k(suggested: Sequence[int], liked: set[int], k: int) -> float:
    dcg = sum(
        1.0 / math.log2(position + 2)
        for position, item in enumerate(suggested[:k])
        if item in liked
    )
    ideal = sum(1.0 / math.log2(position + 2) for position in range(min(len(liked), k)))
    return dcg / ideal if ideal else 0.0


def rmse(predicted: np.ndarray, actual: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(predicted) - np.asarray(actual)) ** 2)))


def evaluate_lists(recommender: Recommender, split: Split, relevant_stars: int, k: int):
    """Precision@k and NDCG@k for each model alone, the combined list and the explorer."""
    test = split.test
    liked_rows = test[test.rating >= relevant_stars]
    liked_by_user = liked_rows.groupby("u")["i"].apply(lambda s: set(s.tolist())).to_dict()
    names = [*RANKED_MODELS, "combined list"]
    totals = {name: [0.0, 0.0] for name in names}
    explorer_hits = 0
    explorer_shown = 0
    for u, liked in liked_by_user.items():
        for model in RANKED_MODELS:
            top = recommender.top_k(model, int(u), k).tolist()
            totals[model][0] += precision_at_k(top, liked, k)
            totals[model][1] += ndcg_at_k(top, liked, k)
        listed = recommender.recommend(int(u))
        items = [s.item for s in listed]
        totals["combined list"][0] += precision_at_k(items, liked, k)
        totals["combined list"][1] += ndcg_at_k(items, liked, k)
        explorer = [s.item for s in listed if s.model == "explorer"]
        explorer_hits += sum(1 for item in explorer if item in liked)
        explorer_shown += len(explorer)
    users = len(liked_by_user)
    results = {
        name: {"precision_at_k": p / users, "ndcg_at_k": n / users}
        for name, (p, n) in totals.items()
    }
    results["explorer"] = {"hit_rate": explorer_hits / max(1, explorer_shown)}
    return results, users
