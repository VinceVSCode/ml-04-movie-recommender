"""Every setting of the project, in one place.

A stronger machine changes values here (for example more factors or epochs) and runs the
same commands. The defaults keep a run on a 2-core laptop CPU to a few minutes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """All settings. Paths are relative to ``root``, the folder the commands run in."""

    root: Path = Path(".")
    seed: int = 42

    # The temporal split: each user's latest ratings are the test set.
    test_per_user: int = 10
    # A test rating of this many stars or more counts as a film the user liked.
    relevant_stars: int = 4
    # Length of every recommendation list.
    top_k: int = 10

    # Popularity: an average of stars pulled towards the overall average by this many
    # imaginary ratings, so a film with two 5-star ratings does not top the list.
    prior_ratings: int = 20

    # Item-item collaborative filtering: how many most similar rated films predict a rating.
    neighbours: int = 30
    # Similarities over fewer shared users than this are shrunk towards zero.
    shrink: int = 25

    # Matrix factorization (alternating least squares, matrix_factorization.py).
    factors: int = 32
    epochs: int = 12
    regularization: float = 5.0
    init_scale: float = 0.1

    # The 3-3-2-2 list: slots per model, in this order.
    slots_popularity: int = 3
    slots_item_item: int = 3
    slots_matrix_factorization: int = 2
    slots_explorer: int = 2

    # The explorer (the 4th model): the last films that decide the genres, the chance of
    # using them instead of the user's most-rated genre, and the share of the most-rated
    # films that count as popular.
    explorer_window: int = 5
    explorer_recent_chance: float = 0.8
    explorer_popular_share: float = 0.10

    # CPU threads for NumPy's linear algebra.
    max_threads: int = 2

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def model_dir(self) -> Path:
        return self.root / "models"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"
