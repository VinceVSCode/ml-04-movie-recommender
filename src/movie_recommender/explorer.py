"""The explorer, the 4th model: two films that follow the user's genres.

Rules (the owner's, 2026-12-19 and 2026-12-29):

- Every film the user rated counts as watched.
- The genres: with a chance of ``explorer_recent_chance`` (80%) the dominant genres of
  the user's last ``explorer_window`` (5) rated films, the genre or genres that appear
  in most of them (ties are all kept); otherwise (20%) the user's most-rated genre over
  their whole history. The chance is drawn with a generator seeded by the user's id, so
  a user always gets the same choice and the scores can be reproduced.
- A film matches if it has every chosen genre; if no unwatched film does, one that has
  at least one of them.
- Slot 1, popular and similar: the matching film with the most ratings.
- Slot 2, similar but not popular: among matching films outside the
  ``explorer_popular_share`` (10%) most-rated, the one most similar (item-item) to the
  last 5 films.
- No history: 1 top-rated film (highest pulled average) and 1 popular film instead.

Films already in the list, or already rated, are never chosen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Pick:
    item: int
    slot: str  # "popular", "hidden", "top rated", or "popular (no history)"
    genres: tuple[str, ...]
    source: str  # "last films", "most-rated genre", or "no history"


class Explorer:
    def __init__(
        self,
        genres: list[list[str]],
        counts: np.ndarray,
        top_rated: np.ndarray,
        window: int,
        recent_chance: float,
        popular_share: float,
        seed: int,
    ) -> None:
        self.genre_names = sorted({g for film in genres for g in film})
        column = {g: n for n, g in enumerate(self.genre_names)}
        # One row per film, one column per genre: True where the film has the genre.
        self.matrix = np.zeros((len(genres), len(self.genre_names)), dtype=bool)
        for i, film in enumerate(genres):
            self.matrix[i, [column[g] for g in film]] = True
        self.counts = counts
        self.top_rated = top_rated
        self.window = window
        self.recent_chance = recent_chance
        self.seed = seed
        cutoff = max(1, int(round(popular_share * len(counts))))
        self.popular = np.zeros(len(counts), dtype=bool)
        self.popular[np.argsort(-counts, kind="stable")[:cutoff]] = True

    def choose_genres(self, user_id: int, history: np.ndarray) -> tuple[list[int], str]:
        """Genre columns to follow, and where they came from. ``history`` is oldest first."""
        draw = np.random.default_rng([self.seed, user_id]).random()
        if draw < self.recent_chance:
            counts = self.matrix[history[-self.window :]].sum(axis=0)
            best = counts.max()
            return [int(g) for g in np.flatnonzero(counts == best)], "last films"
        counts = self.matrix[history].sum(axis=0)
        return [int(np.argmax(counts))], "most-rated genre"

    def pick(
        self,
        user_id: int,
        history: np.ndarray,
        blocked: np.ndarray,
        similarity_to_recent: np.ndarray | None,
    ) -> list[Pick]:
        """The two films.

        ``blocked`` marks films that cannot be chosen (rated, already listed, or outside a
        genre filter); ``similarity_to_recent`` scores every film against the last films.
        """
        if len(history) == 0:
            return self._no_history(blocked)
        columns, source = self.choose_genres(user_id, history)
        genres = tuple(self.genre_names[g] for g in columns)
        open_ = ~blocked
        open_[history] = False
        matching = open_ & self.matrix[:, columns].all(axis=1)
        if not matching.any():
            matching = open_ & self.matrix[:, columns].any(axis=1)
        picks: list[Pick] = []
        if matching.any():
            first = _best(matching, self.counts)
            picks.append(Pick(first, "popular", genres, source))
            hidden = matching & ~self.popular
            hidden[first] = False
            if hidden.any():
                closeness = (
                    similarity_to_recent
                    if similarity_to_recent is not None
                    else np.zeros(len(self.counts))
                )
                # Most similar first; ties go to the more-rated film.
                second = _best(hidden, closeness + 1e-9 * self.counts / max(1, self.counts.max()))
                picks.append(Pick(second, "hidden", genres, source))
        return picks

    def _no_history(self, blocked: np.ndarray) -> list[Pick]:
        best = _best(~blocked, self.top_rated)
        rest = ~blocked
        rest[best] = False
        popular = _best(rest, self.counts)
        return [
            Pick(best, "top rated", (), "no history"),
            Pick(popular, "popular (no history)", (), "no history"),
        ]


def _best(mask: np.ndarray, score: np.ndarray) -> int:
    """The highest-scoring film where ``mask`` is True; ties go to the lower number."""
    masked = np.where(mask, score.astype(np.float64), -np.inf)
    return int(np.argmax(masked))
