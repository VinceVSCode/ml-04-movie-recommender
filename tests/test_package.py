"""The package imports and has a version."""

from __future__ import annotations

import movie_recommender


def test_package_has_a_version() -> None:
    assert movie_recommender.__version__ == "1.0.0"
