"""The explorer's rules and the 3-3-2-2 list (here 1-1-1-2, from the test settings)."""

from __future__ import annotations

import numpy as np

from movie_recommender.explorer import Explorer
from movie_recommender.recommender import Recommender

GENRES = [
    ["Comedy"],
    ["Comedy"],
    ["Comedy", "Romance"],
    ["Drama"],
    ["Drama"],
    ["Drama"],
    ["Action"],
]
COUNTS = np.array([50, 40, 5, 60, 30, 4, 20])
TOP_RATED = np.array([3.0, 3.5, 4.8, 3.2, 4.0, 4.9, 2.0])


def explorer(chance: float = 1.0, share: float = 0.3) -> Explorer:
    return Explorer(
        GENRES, COUNTS, TOP_RATED, window=3, recent_chance=chance, popular_share=share, seed=1
    )


def test_the_genres_come_from_the_last_films_or_the_most_rated_genre() -> None:
    history = np.array([3, 4, 0, 1])  # drama, drama, then comedy, comedy
    e = explorer(chance=1.0)
    columns, source = e.choose_genres(7, history)
    assert [e.genre_names[c] for c in columns] == ["Comedy"] and source == "last films"
    assert explorer(chance=0.0).choose_genres(7, history)[1] == "most-rated genre"


def test_the_draw_is_the_same_for_a_user_and_about_80_percent_over_users() -> None:
    e = Explorer(GENRES, COUNTS, TOP_RATED, 3, 0.8, 0.3, seed=42)
    history = np.array([0, 1, 3])
    assert e.choose_genres(5, history) == e.choose_genres(5, history)
    recent = sum(e.choose_genres(u, history)[1] == "last films" for u in range(2000))
    assert 0.77 < recent / 2000 < 0.83


def test_tied_genres_are_combined() -> None:
    history = np.array([0, 3])  # one comedy, one drama
    columns, _ = explorer().choose_genres(1, history)
    assert len(columns) == 2


def test_slot_1_is_popular_and_slot_2_is_outside_the_most_rated() -> None:
    e = explorer()
    blocked = np.zeros(len(GENRES), dtype=bool)
    closeness = np.array([0.0, 0.1, 0.9, 0.0, 0.2, 0.3, 0.0])
    picks = e.pick(1, np.array([3, 0]), blocked, closeness)  # last films: Drama, Comedy
    assert [p.slot for p in picks] == ["popular", "hidden"]
    # Comedy and Drama together match no film, so one of them is enough.
    first, second = picks
    assert first.item == 1  # the most-rated unwatched comedy or drama
    assert not e.popular[second.item] and second.item == 2  # the closest less-rated one


def test_rated_and_blocked_films_are_never_picked() -> None:
    blocked = np.zeros(len(GENRES), dtype=bool)
    blocked[1] = True
    picks = explorer().pick(1, np.array([0]), blocked, None)
    assert all(p.item not in (0, 1) for p in picks)


def test_with_no_history_it_picks_a_top_rated_and_a_popular_film() -> None:
    picks = explorer().pick(1, np.array([], dtype=int), np.zeros(len(GENRES), bool), None)
    assert [p.slot for p in picks] == ["top rated", "popular (no history)"]
    assert picks[0].item == 5 and picks[1].item == 3


def test_the_list_has_the_slots_in_order_and_no_repeats(recommender: Recommender) -> None:
    for u in range(6):
        listed = recommender.recommend(u)
        models = [s.model for s in listed]
        assert models[:3] == ["popularity", "item-item", "matrix factorization"]
        assert models[3:] == ["explorer", "explorer"]
        items = [s.item for s in listed]
        assert len(items) == len(set(items))
        assert not set(items) & set(recommender.history(u)["item"])
        assert all(s.reason for s in listed)


def test_a_new_user_gets_popular_films_and_the_no_history_pair(recommender) -> None:
    listed = recommender.recommend(None)
    assert [s.model for s in listed][:3] == ["popularity", "item-item", "matrix factorization"]
    assert "No ratings yet" in listed[-1].reason


def test_a_genre_filter_keeps_every_slot_in_that_genre(recommender) -> None:
    for s in recommender.recommend(0, genre="drama"):
        assert "Drama" in recommender.parts.genres[s.item]


def test_saved_models_give_the_same_lists(recommender, settings) -> None:
    recommender.save(settings.model_dir)
    loaded = Recommender.load(settings.model_dir, settings)
    for u in (0, 3, None):
        assert [s.item for s in loaded.recommend(u)] == [s.item for s in recommender.recommend(u)]
    assert loaded.user_number(4) == 3 and loaded.user_number(99) is None
