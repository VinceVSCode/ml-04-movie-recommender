"""Reading MovieLens from its zip, and the download's checks, without the network."""

from __future__ import annotations

import hashlib
import io
import zipfile

import pytest

from movie_recommender import data
from movie_recommender.data import download, load, zip_path


def _zip(path) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("ml-1m/ratings.dat", "1::10::5::100\n1::20::3::101\n2::10::4::102\n")
        archive.writestr(
            "ml-1m/movies.dat",
            "10::Amélie (2001)::Comedy|Romance\n20::Heat (1995)::Action\n".encode("latin-1"),
        )
    content = buffer.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return content


def test_ratings_and_films_are_read_from_the_zip(settings) -> None:
    _zip(zip_path(settings))
    dataset = load(settings)
    assert dataset.ratings.to_dict("list") == {
        "user": [1, 1, 2],
        "item": [10, 20, 10],
        "rating": [5, 3, 4],
        "timestamp": [100, 101, 102],
    }
    assert dataset.movies.title.tolist() == ["Amélie (2001)", "Heat (1995)"]
    assert dataset.movies.genres.tolist() == [["Comedy", "Romance"], ["Action"]]
    assert dataset.movies.year.tolist() == [2001, 1995]


def test_a_file_that_matches_the_md5_is_not_downloaded_again(settings, monkeypatch) -> None:
    content = _zip(zip_path(settings))
    monkeypatch.setattr(data, "MD5", hashlib.md5(content).hexdigest())
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *a, **k: pytest.fail("network"))
    assert download(settings, log=lambda _: None) == zip_path(settings)


def test_a_download_that_does_not_match_the_md5_is_refused(settings, monkeypatch) -> None:
    class Answer(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *a, **k: Answer(b"not the zip"))
    with pytest.raises(RuntimeError, match="MD5"):
        download(settings, log=lambda _: None)
    assert not zip_path(settings).exists()
