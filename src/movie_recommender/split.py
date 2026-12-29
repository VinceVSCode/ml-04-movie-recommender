"""The temporal train/test split, and the numbering of users and films.

Each user's latest ratings (by time) form the test set; everything before them is the
training set. No model can learn from a rating made after the ones it is tested on,
which a random split would allow. Ratings made in the same second are ordered by film
id, so the split is the same on every run.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Split:
    """Train and test ratings, with users and films numbered 0, 1, 2, ... (``u`` and ``i``).

    ``users`` and ``items`` hold the original MovieLens ids, in the order of those numbers.
    """

    train: pd.DataFrame
    test: pd.DataFrame
    users: np.ndarray
    items: np.ndarray

    @property
    def n_users(self) -> int:
        return len(self.users)

    @property
    def n_items(self) -> int:
        return len(self.items)

    def dense_train(self) -> np.ndarray:
        """The training ratings as a users x films matrix; 0 means not rated."""
        matrix = np.zeros((self.n_users, self.n_items), dtype=np.float32)
        matrix[self.train.u.to_numpy(), self.train.i.to_numpy()] = self.train.rating.to_numpy()
        return matrix


def temporal_split(ratings: pd.DataFrame, test_per_user: int) -> Split:
    """Put each user's ``test_per_user`` latest ratings in the test set.

    Users with no more ratings than that keep them all for training (none in MovieLens
    1M, where every user has at least 20).
    """
    ordered = ratings.sort_values(["user", "timestamp", "item"], kind="stable")
    from_end = ordered.groupby("user").cumcount(ascending=False)
    counts = ordered.groupby("user")["item"].transform("size")
    is_test = (from_end < test_per_user) & (counts > test_per_user)
    users = np.sort(ratings.user.unique())
    items = np.sort(ratings.item.unique())
    numbered = ordered.assign(
        u=np.searchsorted(users, ordered.user.to_numpy()).astype(np.int32),
        i=np.searchsorted(items, ordered.item.to_numpy()).astype(np.int32),
    )
    train = numbered[~is_test].reset_index(drop=True)
    test = numbered[is_test].reset_index(drop=True)
    return Split(train=train, test=test, users=users, items=items)
