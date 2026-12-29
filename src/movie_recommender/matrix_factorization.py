"""Matrix factorization in NumPy, trained by alternating least squares (ALS).

The model (docs/matrix_factorization.md explains every step and how to check it):

    predicted stars  r̂(u, i) = mu + b_u + b_i + p_u · q_i

    mu        the average of all training ratings (fixed)
    b_u, b_i  how much user u rates above average, and film i is rated above average
    p_u, q_i  ``factors`` hidden traits of the user and of the film

Training minimises the squared error on the training ratings plus a penalty that keeps
the learned values small:

    L = sum over ratings (r - r̂)²  +  regularization · (sum of b_u², p_u², b_i², q_i²)

ALS alternates two exact steps. With the films fixed, each user's (b_u, p_u) is the
solution of a small ridge regression on that user's ratings; then, with the users fixed,
the same for each film's (b_i, q_i). Each step can only lower L, so L never rises from
one step to the next: a test checks this.
"""

from __future__ import annotations

import numpy as np

from movie_recommender.split import Split


class MatrixFactorization:
    def __init__(
        self, factors: int, epochs: int, regularization: float, init_scale: float, seed: int
    ) -> None:
        self.factors = factors
        self.epochs = epochs
        self.regularization = regularization
        self.init_scale = init_scale
        self.seed = seed

    def fit(self, split: Split, log=None) -> MatrixFactorization:
        train = split.train
        u, i = train.u.to_numpy(), train.i.to_numpy()
        r = train.rating.to_numpy().astype(np.float64)
        rng = np.random.default_rng(self.seed)
        self.mu = float(r.mean())
        self.user_bias = np.zeros(split.n_users)
        self.item_bias = np.zeros(split.n_items)
        self.P = rng.normal(0.0, self.init_scale, (split.n_users, self.factors))
        self.Q = rng.normal(0.0, self.init_scale, (split.n_items, self.factors))
        by_user = _group(u, split.n_users)
        by_item = _group(i, split.n_items)
        self.history: list[float] = [self.objective(u, i, r)]
        for epoch in range(1, self.epochs + 1):
            # Users' step: the targets leave out what the films explain on their own.
            _solve_side(
                by_user,
                i,
                r - self.mu - self.item_bias[i],
                self.Q,
                self.P,
                self.user_bias,
                self.regularization,
            )
            # Films' step: the same with the roles swapped.
            _solve_side(
                by_item,
                u,
                r - self.mu - self.user_bias[u],
                self.P,
                self.Q,
                self.item_bias,
                self.regularization,
            )
            self.history.append(self.objective(u, i, r))
            if log:
                log(f"  epoch {epoch}/{self.epochs}: training RMSE {self.rmse(u, i, r):.4f}")
        return self

    def predict(self, u: np.ndarray, i: np.ndarray) -> np.ndarray:
        raw = self.mu + self.user_bias[u] + self.item_bias[i] + np.sum(self.P[u] * self.Q[i], 1)
        return np.clip(raw, 1.0, 5.0)

    def scores(self, u: int) -> np.ndarray:
        """Predicted stars for every film (unclipped), for ranking."""
        return self.mu + self.user_bias[u] + self.item_bias + self.Q @ self.P[u]

    def objective(self, u: np.ndarray, i: np.ndarray, r: np.ndarray) -> float:
        """L: squared error plus the penalty, as defined above."""
        raw = self.mu + self.user_bias[u] + self.item_bias[i] + np.sum(self.P[u] * self.Q[i], 1)
        penalty = (
            np.sum(self.user_bias**2)
            + np.sum(self.P**2)
            + np.sum(self.item_bias**2)
            + np.sum(self.Q**2)
        )
        return float(np.sum((r - raw) ** 2) + self.regularization * penalty)

    def rmse(self, u: np.ndarray, i: np.ndarray, r: np.ndarray) -> float:
        return float(np.sqrt(np.mean((r - self.predict(u, i)) ** 2)))


def _group(index: np.ndarray, size: int) -> list[np.ndarray]:
    """For each user (or film), the positions of its ratings."""
    order = np.argsort(index, kind="stable")
    starts = np.searchsorted(index[order], np.arange(size + 1))
    return [order[starts[k] : starts[k + 1]] for k in range(size)]


def _solve_side(
    groups: list[np.ndarray],
    other: np.ndarray,
    target: np.ndarray,
    other_factors: np.ndarray,
    factors: np.ndarray,
    bias: np.ndarray,
    regularization: float,
) -> None:
    """Set each row's bias and factors to the exact ridge solution, the other side fixed.

    For one user: X has a row [1, q_i] per rated film i, y holds the targets, and
    w = [b_u, p_u] solves (XᵀX + regularization·I) w = Xᵀy.
    """
    k = other_factors.shape[1]
    ridge = regularization * np.eye(k + 1)
    for row, positions in enumerate(groups):
        if len(positions) == 0:
            bias[row] = 0.0
            factors[row] = 0.0
            continue
        X = np.empty((len(positions), k + 1))
        X[:, 0] = 1.0
        X[:, 1:] = other_factors[other[positions]]
        w = np.linalg.solve(X.T @ X + ridge, X.T @ target[positions])
        bias[row] = w[0]
        factors[row] = w[1:]
