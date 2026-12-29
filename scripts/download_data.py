"""Download MovieLens 1M into data/raw/ (6 MB), once. Usage: python scripts/download_data.py"""

from __future__ import annotations

import sys

from movie_recommender.config import Settings
from movie_recommender.data import download, load


def main() -> int:
    settings = Settings()
    path = download(settings)
    data = load(settings)
    print(
        f"{path}: {len(data.ratings):,} ratings by {data.ratings.user.nunique():,} users "
        f"of {data.ratings.item.nunique():,} films ({len(data.movies):,} films listed)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
