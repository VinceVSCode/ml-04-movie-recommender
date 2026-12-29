# Movie Recommender

Film suggestions from MovieLens 1M: a popularity baseline, item-item collaborative filtering,
matrix factorization written in NumPy, and a genre "explorer", evaluated on each user's latest
ratings and served by a small FastAPI app.

## Demo

![The suggestions page for user 1: ten films as cards with genres, average stars and number of ratings](docs/media/thumbnail.png)

There is no hosted demo: the app runs on your own machine once the models are trained (see
Quick start). More images: [the popups that say which model suggested a film, and why](docs/media/demo.png),
and [the comparison of the models](docs/media/results.png).

## Core focus

Recommendation systems and how to evaluate them correctly: a temporal split, so no model
learns from the future it is tested on, and ranking measures next to the rating error.

## Skills demonstrated

- **Recommender systems:** four models, combined into one list of 10 with a reason per film.
- **Collaborative filtering:** item-item similarity from centred ratings, shrunk when few
  users share two films.
- **Matrix factorization:** biases and 32 hidden traits per user and film, trained by
  alternating least squares in NumPy ([how it works](docs/matrix_factorization.md)).
- **Ranking metrics:** Precision@10 and NDCG@10, plus RMSE for predicted stars.
- **Pandas:** reading, splitting and grouping a million ratings.
- **FastAPI:** a JSON API and two server-rendered pages.

## Quick start

Needs Python 3.12 or later. Training downloads MovieLens 1M (6 MB) the first time and takes
about a minute on a 2-core laptop CPU; the evaluation takes another minute.

```bash
python -m venv .venv && .venv/Scripts/activate
```

```bash
pip install -e ".[dev]"
```

```bash
python scripts/train.py
```

Then start the app with `python scripts/serve.py` and open http://127.0.0.1:8000. On macOS or
Linux, activate the environment with `source .venv/bin/activate`.

### Run with Docker instead

```bash
docker compose up
```

The first time, Docker builds the image, the `train` service downloads the data and trains,
writing `data/`, `models/` and `reports/` in the project folder, and then the app starts at
http://127.0.0.1:8000. Later runs find `models/recommender.npz` and start the app at once.
To train again: `docker compose run --build --rm train python scripts/train.py`. On Linux the
files Docker writes belong to root; `sudo chown -R $USER: data models reports` makes them yours.

## How it works

```
MovieLens 1M (1,000,209 ratings, 6,040 users, 3,706 films)
  └─► temporal split: each user's 10 latest ratings are the test set
        ├─► popularity            ─┐
        ├─► item-item             ─┼─► the 3-3-2-2 list ─► FastAPI app
        ├─► matrix factorization  ─┤        │
        └─► explorer (genres)     ─┘        └─► Precision@10, NDCG@10, RMSE
```

- **Data** (`data.py`, `scripts/download_data.py`): the zip is downloaded once, checked against
  the MD5 GroupLens publishes, and read without extracting it.
- **Split** (`split.py`): per user, the 10 latest ratings (by time) form the test set, 60,400
  in all; the other 939,809 are for training. A test film rated 4 or 5 stars counts as liked.
- **Popularity** (`popularity.py`): the most-rated films. For predicted stars, each film's
  average pulled towards the overall average by 20 imaginary ratings.
- **Item-item** (`item_item.py`): two films are similar when the same users rated both above,
  or both below, their own average (cosine of centred ratings). A film's predicted stars come
  from the user's 30 most similar rated films; the ranking uses each film's 30 nearest films.
- **Matrix factorization** (`matrix_factorization.py`): predicted stars = average + user bias
  + film bias + the match of 32 hidden traits, trained by alternating least squares for 12
  rounds. [docs/matrix_factorization.md](docs/matrix_factorization.md) explains each step and
  how the tests check it.
- **Explorer** (`explorer.py`): two films that follow the user's genres. With an 80% chance
  the genres that appear most in the last 5 rated films, otherwise the user's most-rated genre
  (drawn with a fixed seed per user). Slot 1: the most-rated unwatched film in those genres.
  Slot 2: the one outside the 10% most-rated films that is most similar to the last 5 films.
  Without ratings: a top-rated and a popular film.
- **The list** (`recommender.py`): 3 films from popularity, 3 from item-item, 2 from matrix
  factorization and 2 from the explorer, never repeating a film or showing a rated one. A new
  user gets popular films in the first 8 slots.
- **The app** (`app.py`, `templates/`, `static/`): suggestions as cards; hovering a card shows
  which model suggested it and why, and clicking it keeps that popup open, with a darker frame,
  until you click elsewhere or press Escape; the explorer's films are apart, with a popup on how it
  works; a user number box, a Random user button and a New user link; a genre search; the
  rating history on its own tab; light and dark themes. The same data is in a JSON API:
  `/api/users/{id}/suggestions?genre=`, `/api/users/{id}/history`, `/api/genres`,
  `/api/random-user`, `/api/new-user/suggestions`.
- **Settings** (`config.py`): every setting, including the seed, the split, the model sizes,
  the slots, the explorer's rules and the CPU threads.

Design choices and their trade-offs are in [docs/decisions.md](docs/decisions.md).

### Data

[MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) by GroupLens Research at the
University of Minnesota: F. Maxwell Harper and Joseph A. Konstan, 2015, "The MovieLens
Datasets: History and Context", ACM TiiS 5(4), article 19. Its licence allows research use but
not redistribution or commercial use, so it is downloaded at run time and is not in this
repository. This project is not endorsed by the University of Minnesota or GroupLens.

## Results

**These numbers come from a short CPU run** with untuned settings (`config.py`): about 40
seconds of training on two threads of a 2-core laptop CPU (Intel i5-6300U).

On the 60,400 test ratings (RMSE) and the 5,832 users with a liked test film (ranking):

| Model | RMSE | Precision@10 | NDCG@10 |
|---|---:|---:|---:|
| Popularity | 1.0079 | 0.0327 | 0.0452 |
| Item-item | 0.9605 | **0.0442** | **0.0624** |
| Matrix factorization | **0.9393** | 0.0240 | 0.0339 |
| Combined 3-3-2-2 list | – | 0.0423 | 0.0556 |

![Precision@10 and NDCG@10 for the three models and the combined list](docs/media/results.png)

- Item-item finds liked films best: about 1 in 23 of its suggestions is a film the user later
  rated 4 or 5 stars, against 1 in 31 for popularity.
- Matrix factorization predicts stars best (lowest RMSE) but ranks worst. It is trained to
  predict stars for the films people chose to rate, and that does not tell it which films a
  user will choose to watch next. Its top films are less-watched ones: a median of 916 ratings
  each, against 1,516 for item-item and 2,451 for popularity (500 random users).
- The combined list sits close to item-item: its 3 item-item films carry it, and the matrix
  factorization slots pull it down. The explorer's films were liked test films 5.05% of the
  time, more than any single model's suggestions.
- These scores are low in absolute terms because a list of 10 out of 3,706 films is judged
  only on the 10 films each user rated next.

All numbers are in [reports/metrics.md](reports/metrics.md) and
[reports/metrics.json](reports/metrics.json), written by `python scripts/train.py` with the
seed fixed in `config.py`. ML-12 compares against this table.

## Tests

```bash
ruff check .
```

```bash
pytest
```

```bash
python scripts/validate_portfolio.py
```

The 84 tests use a tiny made-up dataset (14 films, 7 users) and download nothing. They cover
reading the zip and the download's checks, the split, each model (including the checks listed
in [docs/matrix_factorization.md](docs/matrix_factorization.md)), every rule of the explorer,
the 3-3-2-2 list, saving and loading, the measures (checked by hand), the results files, and
the app's pages and API.

## Limitations

- **A short, untuned CPU run.** No setting was tuned, and there is no validation split to tune
  on; tuning on the test set would make its scores mean less.
- **Matrix factorization ranks poorly**, for the reason above.
- **A per-user temporal split.** Each user's own latest ratings are the test set, so one
  user's test ratings can be older than another user's training ratings.
- **The explorer's rules leave choices open.** Where the owner's rules did not say,
  `docs/decisions.md` records the reading used (combined genres, the ranking of slot 2).
- **Every MovieLens user has at least 20 ratings,** so the no-history case only appears for the
  app's New user and is not part of the evaluation.
- **Models are trained on the training split only**, so the app does not use each user's 10
  latest ratings.
- **The app has no phone layout yet** (see Considered improvements).

## Considered improvements

- A phone layout: cards in one column on narrow screens.
- A validation split (each user's ratings before the test ones) to tune the settings.
- Train matrix factorization for ranking (for example on which films were watched, with a
  pairwise ranking loss) instead of for stars.
- Retrain on all ratings for the app, after the evaluation.
- Diversity and novelty measures, so the explorer's aim can be measured as well as its hits.

## License

MIT for the code and documentation. See [LICENSE](LICENSE). The licence does not cover
MovieLens 1M or the film titles and genres shown from it.
