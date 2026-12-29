"""Train the four models, save them, and write the results.

Usage: python scripts/train.py [--if-missing]

It downloads MovieLens 1M the first time (6 MB, into data/raw/), splits each user's
latest ratings off as the test set, trains popularity, item-item and matrix
factorization, saves everything to models/recommender.npz, and writes reports/metrics.json,
reports/metrics.md and reports/figures/comparison.png. Every setting is in config.py.
With --if-missing it does nothing when models/recommender.npz already exists (Docker
Compose uses this, so later runs go straight to the app).
"""

from __future__ import annotations

import os
import sys
import time

from movie_recommender.config import Settings

SETTINGS = Settings()
# Keep the CPU light: NumPy's linear algebra uses at most this many threads.
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, str(SETTINGS.max_threads))

from dataclasses import asdict  # noqa: E402

from movie_recommender.data import download, load  # noqa: E402
from movie_recommender.evaluate import evaluate_lists, rmse  # noqa: E402
from movie_recommender.item_item import ItemItem  # noqa: E402
from movie_recommender.matrix_factorization import MatrixFactorization  # noqa: E402
from movie_recommender.popularity import Popularity  # noqa: E402
from movie_recommender.recommender import Recommender  # noqa: E402
from movie_recommender.reports import write_reports  # noqa: E402
from movie_recommender.split import temporal_split  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    s = SETTINGS
    args = sys.argv[1:] if argv is None else argv
    if "--if-missing" in args and (s.model_dir / "recommender.npz").exists():
        print("The models are already trained (models/recommender.npz), so training is skipped.")
        return 0
    start = time.perf_counter()
    download(s)
    data = load(s)
    split = temporal_split(data.ratings, s.test_per_user)
    print(
        f"{len(split.train):,} training and {len(split.test):,} test ratings; "
        f"{split.n_users:,} users, {split.n_items:,} films."
    )
    print("Training popularity and item-item ...")
    popularity = Popularity(s.prior_ratings).fit(split)
    item_item = ItemItem(s.neighbours, s.shrink).fit(split)
    print("Training matrix factorization ...")
    mf = MatrixFactorization(s.factors, s.epochs, s.regularization, s.init_scale, s.seed)
    mf.fit(split, log=print)
    recommender = Recommender.from_models(split, data.movies, popularity, item_item, mf, s)
    saved = recommender.save(s.model_dir)
    trained = time.perf_counter()

    print("Evaluating ...")
    u, i, r = split.test.u.to_numpy(), split.test.i.to_numpy(), split.test.rating.to_numpy()
    errors = {
        "popularity": rmse(popularity.predict(u, i), r),
        "item-item": rmse(item_item.predict(u, i), r),
        "matrix factorization": rmse(mf.predict(u, i), r),
    }
    lists, users = evaluate_lists(recommender, split, s.relevant_stars, s.top_k)
    for name, value in errors.items():
        lists[name]["rmse"] = value
    done = time.perf_counter()
    settings = {k: v for k, v in asdict(s).items() if k != "root"}
    metrics = {
        "models": lists,
        "users_evaluated": users,
        "seconds": {"train": round(trained - start, 1), "evaluate": round(done - trained, 1)},
        "settings": settings,
    }
    paths = write_reports(metrics, s.reports_dir)
    print()
    print((s.reports_dir / "metrics.md").read_text(encoding="utf-8"))
    print(f"Saved the models in {saved} and the results in {', '.join(str(p) for p in paths)}.")
    print("Next: python scripts/serve.py starts the app at http://127.0.0.1:8000")
    return 0


if __name__ == "__main__":
    sys.exit(main())
