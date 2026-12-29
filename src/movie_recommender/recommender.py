"""The four models together: the 3-3-2-2 list with a reason per film, saved and loaded.

The list for a user, in this order, never repeating a film or showing one they rated:

1. ``slots_popularity`` (3) films from the popularity baseline,
2. ``slots_item_item`` (3) from item-item collaborative filtering,
3. ``slots_matrix_factorization`` (2) from matrix factorization,
4. ``slots_explorer`` (2) from the explorer (explorer.py).

A user with no ratings (a new user in the app) gets popularity in the first three
groups, since the other models need ratings, and the explorer's no-history pair.
A genre filter keeps every slot to films of that genre.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from movie_recommender.config import Settings
from movie_recommender.explorer import Explorer, Pick
from movie_recommender.item_item import ItemItem
from movie_recommender.matrix_factorization import MatrixFactorization
from movie_recommender.popularity import Popularity
from movie_recommender.split import Split

MODELS = ("popularity", "item-item", "matrix factorization", "explorer")


@dataclass(frozen=True)
class Suggestion:
    item: int  # film number in the models (0, 1, 2, ...)
    model: str  # one of MODELS
    reason: str


@dataclass
class Parts:
    """Everything the list needs; built by training, or loaded from models/."""

    users: np.ndarray  # MovieLens user ids, by user number
    items: np.ndarray  # MovieLens film ids, by film number
    titles: list[str]
    genres: list[list[str]]
    # Training ratings, sorted by user number, then time: the users' histories.
    u: np.ndarray
    i: np.ndarray
    rating: np.ndarray
    timestamp: np.ndarray
    # Popularity.
    counts: np.ndarray
    average: np.ndarray
    # Item-item.
    user_mean: np.ndarray
    similarity: np.ndarray
    top: np.ndarray
    # Matrix factorization.
    mu: float
    user_bias: np.ndarray
    item_bias: np.ndarray
    P: np.ndarray
    Q: np.ndarray


class Recommender:
    def __init__(self, parts: Parts, settings: Settings) -> None:
        self.parts = parts
        self.settings = settings
        self._starts = np.searchsorted(parts.u, np.arange(len(parts.users) + 1))
        self.explorer = Explorer(
            parts.genres,
            parts.counts,
            parts.average,
            settings.explorer_window,
            settings.explorer_recent_chance,
            settings.explorer_popular_share,
            settings.seed,
        )
        self.genre_names = self.explorer.genre_names

    # --- building ------------------------------------------------------------------

    @classmethod
    def from_models(
        cls,
        split: Split,
        movies: pd.DataFrame,
        popularity: Popularity,
        item_item: ItemItem,
        mf: MatrixFactorization,
        settings: Settings,
    ) -> Recommender:
        films = movies.set_index("item").loc[split.items]
        train = split.train
        parts = Parts(
            users=split.users,
            items=split.items,
            titles=films["title"].tolist(),
            genres=films["genres"].tolist(),
            u=train.u.to_numpy(),
            i=train.i.to_numpy(),
            rating=train.rating.to_numpy(),
            timestamp=train.timestamp.to_numpy(),
            counts=popularity.counts,
            average=popularity.average,
            user_mean=item_item.user_mean,
            similarity=item_item.similarity,
            top=item_item.top,
            mu=mf.mu,
            user_bias=mf.user_bias,
            item_bias=mf.item_bias,
            P=mf.P,
            Q=mf.Q,
        )
        return cls(parts, settings)

    def save(self, folder: Path) -> Path:
        """Write every part to ``folder/recommender.npz`` (the similarity as float16)."""
        folder.mkdir(parents=True, exist_ok=True)
        p = self.parts
        path = folder / "recommender.npz"
        np.savez_compressed(
            path,
            users=p.users,
            items=p.items,
            titles=np.array(p.titles, dtype=object),
            genres=np.array(["|".join(g) for g in p.genres], dtype=object),
            u=p.u,
            i=p.i,
            rating=p.rating,
            timestamp=p.timestamp,
            counts=p.counts,
            average=p.average,
            user_mean=p.user_mean,
            similarity=p.similarity.astype(np.float16),
            neighbours=np.array(self.settings.neighbours),
            mu=np.array(p.mu),
            user_bias=p.user_bias,
            item_bias=p.item_bias,
            P=p.P,
            Q=p.Q,
        )
        return path

    @classmethod
    def load(cls, folder: Path, settings: Settings) -> Recommender:
        with np.load(folder / "recommender.npz", allow_pickle=True) as f:
            similarity = f["similarity"].astype(np.float32)
            parts = Parts(
                users=f["users"],
                items=f["items"],
                titles=[str(t) for t in f["titles"]],
                genres=[str(g).split("|") for g in f["genres"]],
                u=f["u"],
                i=f["i"],
                rating=f["rating"],
                timestamp=f["timestamp"],
                counts=f["counts"],
                average=f["average"],
                user_mean=f["user_mean"],
                similarity=similarity,
                top=_keep_neighbours(similarity, int(f["neighbours"])),
                mu=float(f["mu"]),
                user_bias=f["user_bias"],
                item_bias=f["item_bias"],
                P=f["P"],
                Q=f["Q"],
            )
        return cls(parts, settings)

    # --- users -----------------------------------------------------------------------

    @property
    def n_items(self) -> int:
        return len(self.parts.items)

    def user_number(self, user_id: int) -> int | None:
        """The model's number for a MovieLens user id, or None if there is no such user."""
        position = int(np.searchsorted(self.parts.users, user_id))
        if position < len(self.parts.users) and self.parts.users[position] == user_id:
            return position
        return None

    def history(self, u: int | None) -> pd.DataFrame:
        """The user's training ratings, oldest first: item, title, genres, rating, timestamp."""
        if u is None:
            return pd.DataFrame(columns=["item", "title", "genres", "rating", "timestamp"])
        rows = slice(self._starts[u], self._starts[u + 1])
        items = self.parts.i[rows]
        return pd.DataFrame(
            {
                "item": items,
                "title": [self.parts.titles[i] for i in items],
                "genres": [self.parts.genres[i] for i in items],
                "rating": self.parts.rating[rows],
                "timestamp": self.parts.timestamp[rows],
            }
        )

    def _centred(self, u: int) -> np.ndarray:
        vector = np.zeros(self.n_items, dtype=np.float32)
        rows = slice(self._starts[u], self._starts[u + 1])
        vector[self.parts.i[rows]] = self.parts.rating[rows] - self.parts.user_mean[u]
        return vector

    # --- scores ------------------------------------------------------------------------

    def scores(self, model: str, u: int) -> np.ndarray:
        """A ranking score per film for one user (higher is better)."""
        p = self.parts
        if model == "popularity":
            return p.counts.astype(np.float64)
        if model == "item-item":
            return (self._centred(u) @ p.top).astype(np.float64)
        if model == "matrix factorization":
            return p.mu + p.user_bias[u] + p.item_bias + p.Q @ p.P[u]
        raise ValueError(model)

    def genre_mask(self, genre: str | None) -> np.ndarray:
        """True for films of ``genre`` (matched without regard to case); all films if None."""
        if not genre:
            return np.ones(self.n_items, dtype=bool)
        wanted = genre.strip().lower()
        return np.array([any(g.lower() == wanted for g in film) for film in self.parts.genres])

    # --- the list ------------------------------------------------------------------------

    def recommend(self, u: int | None, genre: str | None = None) -> list[Suggestion]:
        """The 3-3-2-2 list for user number ``u`` (None: a user with no ratings)."""
        s = self.settings
        history = self.history(u)
        rated = history["item"].to_numpy(dtype=np.int64)
        blocked = ~self.genre_mask(genre)
        blocked[rated] = True
        listed: list[Suggestion] = []

        groups = [
            ("popularity", s.slots_popularity),
            ("item-item", s.slots_item_item),
            ("matrix factorization", s.slots_matrix_factorization),
        ]
        for model, count in groups:
            # Without ratings, only popularity can rank films.
            source = model if u is not None else "popularity"
            score = self.scores(source, u if u is not None else 0)
            added = 0
            for item in np.argsort(-score, kind="stable"):
                if added == count:
                    break
                if blocked[item]:
                    continue
                blocked[item] = True
                listed.append(Suggestion(int(item), model, self._reason(source, u, int(item))))
                added += 1
        recent = rated[-s.explorer_window :] if len(rated) else rated
        closeness = self.parts.similarity[:, recent].sum(axis=1) if len(recent) else None
        user_id = int(self.parts.users[u]) if u is not None else -1
        for pick in self.explorer.pick(user_id, rated, blocked.copy(), closeness)[
            : s.slots_explorer
        ]:
            blocked[pick.item] = True
            listed.append(Suggestion(pick.item, "explorer", self._explorer_reason(pick)))
        return listed

    def top_k(self, model: str, u: int, k: int) -> np.ndarray:
        """A model's own top ``k`` unrated films, for evaluating it alone."""
        score = self.scores(model, u).copy()
        rows = slice(self._starts[u], self._starts[u + 1])
        score[self.parts.i[rows]] = -np.inf
        return np.argsort(-score, kind="stable")[:k]

    # --- reasons ------------------------------------------------------------------------

    def _reason(self, model: str, u: int | None, item: int) -> str:
        p = self.parts
        if model == "popularity":
            return f"One of the most-rated films: {int(p.counts[item]):,} ratings."
        if model == "item-item" and u is not None:
            rows = slice(self._starts[u], self._starts[u + 1])
            rated, stars = p.i[rows], p.rating[rows]
            liked = stars >= p.user_mean[u]
            pool = rated[liked] if liked.any() else rated
            stars_of = dict(zip(rated.tolist(), stars.tolist(), strict=True))
            closest = int(pool[np.argmax(p.similarity[pool, item])])
            return (
                f"Rated like {p.titles[closest]} ({stars_of[closest]} stars from you) "
                "by the same people."
            )
        if model == "matrix factorization" and u is not None:
            predicted = float(np.clip(self.scores(model, u)[item], 1.0, 5.0))
            return f"Predicted {predicted:.1f} stars from your ratings' hidden traits."
        return ""

    @staticmethod
    def _explorer_reason(pick: Pick) -> str:
        genres = " and ".join(pick.genres)
        where = "your last 5 films" if pick.source == "last films" else "your most-rated genre"
        if pick.slot == "popular":
            return f"A popular {genres} film, from {where}."
        if pick.slot == "hidden":
            return f"A {genres} film outside the 10% most-rated, close to your last films."
        if pick.slot == "top rated":
            return "No ratings yet: one of the highest-rated films."
        return "No ratings yet: a popular film."


def _keep_neighbours(similarity: np.ndarray, neighbours: int) -> np.ndarray:
    """Each film's ``neighbours`` most similar films (columns), the rest set to 0."""
    top = similarity.copy()
    k = min(neighbours, top.shape[0] - 1)
    if k < top.shape[0] - 1:
        weakest = np.argpartition(top, -k, axis=0)[:-k]
        np.put_along_axis(top, weakest, 0.0, axis=0)
    return top
