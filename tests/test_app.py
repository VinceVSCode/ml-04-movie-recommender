"""The app's pages and JSON API, on the tiny models."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from movie_recommender.app import create_app


@pytest.fixture
def client(recommender, settings) -> TestClient:
    return TestClient(create_app(settings, recommender))


def test_the_suggestions_page_shows_cards_with_popups(client, recommender) -> None:
    user = next(u for u in range(6) if any(s.model == "explorer" for s in recommender.recommend(u)))
    page = client.get(f"/?user={user + 1}")
    assert page.status_code == 200
    assert page.text.count('class="card ') == len(recommender.recommend(user))
    assert "Suggested by Popularity" in page.text and "To explore" in page.text
    assert "The explorer picks 2 films" in page.text


def test_the_history_tab_lists_the_ratings_newest_first(client, recommender) -> None:
    page = client.get("/history?user=1")
    assert page.status_code == 200
    titles = recommender.history(0)["title"].tolist()
    assert page.text.index(titles[-1]) < page.text.index(titles[0])


def test_the_new_user_and_random_user(client) -> None:
    assert "Suggestions for a new user" in client.get("/?user=new").text
    answer = client.get("/random", follow_redirects=False)
    assert answer.status_code == 303 and answer.headers["location"].startswith("/?user=")


def test_unknown_users_and_genres_get_a_clear_message(client) -> None:
    assert "There is no user 99" in client.get("/?user=99").text
    page = client.get("/?user=1&genre=<b>x</b>")
    assert "No genre called" in page.text and "<b>x</b>" not in page.text


def test_the_json_api(client) -> None:
    assert client.get("/health").json()["status"] == "ok"
    assert "Comedy" in client.get("/api/genres").json()
    body = client.get("/api/users/1/suggestions", params={"genre": "comedy"}).json()
    assert body["genre"] == "Comedy" and all("Comedy" in s["genres"] for s in body["suggestions"])
    assert len(client.get("/api/users/1/history").json()["ratings"]) == 4
    assert client.get("/api/users/99/suggestions").status_code == 404
    assert client.get("/api/users/1/suggestions", params={"genre": "nope"}).status_code == 422
    assert client.get("/api/new-user/suggestions").json()["user"] is None


def test_without_trained_models_the_app_says_how_to_train(settings) -> None:
    answer = TestClient(create_app(settings)).get("/api/genres")
    assert answer.status_code == 503 and "scripts/train.py" in answer.json()["detail"]
