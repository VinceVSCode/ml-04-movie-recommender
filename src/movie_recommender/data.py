"""MovieLens 1M: download it once, check it, and read its ratings and films.

The data is downloaded at run time and never committed: its licence allows research
use but not redistribution (see the README). The zip is read directly, without
extracting it.
"""

from __future__ import annotations

import hashlib
import io
import ssl
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import certifi
import pandas as pd

from movie_recommender.config import Settings

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
# The MD5 that GroupLens publishes next to the file (ml-1m.zip.md5).
MD5 = "c4d9eecfca2ab87c1945afe126590906"


@dataclass(frozen=True)
class Dataset:
    """Ratings (user, item, rating, timestamp) and films (item, title, year, genres)."""

    ratings: pd.DataFrame
    movies: pd.DataFrame


def zip_path(settings: Settings) -> Path:
    return settings.data_dir / "raw" / "ml-1m.zip"


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def download(settings: Settings, log=print) -> Path:
    """Download the zip if it is missing or damaged, and check it against the MD5."""
    path = zip_path(settings)
    if path.exists() and _md5(path) == MD5:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    log(f"Downloading MovieLens 1M (6 MB) from {URL} ...")
    # Verified against the Mozilla certificate list, which some systems' own lists lack.
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(URL, timeout=120, context=context) as answer:
        content = answer.read()
    if hashlib.md5(content).hexdigest() != MD5:
        raise RuntimeError("The downloaded file does not match GroupLens's published MD5")
    partial = path.with_suffix(".part")
    partial.write_bytes(content)
    partial.replace(path)
    return path


def _read(archive: zipfile.ZipFile, name: str, encoding: str) -> io.StringIO:
    # The files separate fields with "::"; a tab lets pandas use its fast reader.
    text = archive.read(f"ml-1m/{name}").decode(encoding).replace("::", "\t")
    return io.StringIO(text)


def load(settings: Settings) -> Dataset:
    """Read the ratings and films from the downloaded zip."""
    with zipfile.ZipFile(zip_path(settings)) as archive:
        ratings = pd.read_csv(
            _read(archive, "ratings.dat", "ascii"),
            sep="\t",
            names=["user", "item", "rating", "timestamp"],
            dtype={"user": "int32", "item": "int32", "rating": "int8", "timestamp": "int64"},
        )
        movies = pd.read_csv(
            _read(archive, "movies.dat", "latin-1"), sep="\t", names=["item", "title", "genres"]
        )
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype("Int64")
    movies["genres"] = movies["genres"].str.split("|")
    return Dataset(ratings=ratings, movies=movies[["item", "title", "year", "genres"]])
