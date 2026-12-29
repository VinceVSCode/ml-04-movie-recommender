# Results

Written by `python scripts/train.py`. Each user's 10 latest ratings are the test set; a test film rated 4+ stars counts as liked. Ranking measures over 5,832 users with a liked test film.

| Model | RMSE | Precision@10 | NDCG@10 |
|---|---:|---:|---:|
| Popularity | 1.0079 | 0.0327 | 0.0452 |
| Item-item | 0.9605 | 0.0442 | 0.0624 |
| Matrix factorization | 0.9393 | 0.0240 | 0.0339 |
| Combined 3-3-2-2 list | - | 0.0423 | 0.0556 |

Explorer (the 4th model, 2 films per list): 0.0505 of its films were liked test films.

Training: 41 s; evaluation: 64 s.

Settings: {"seed": 42, "test_per_user": 10, "relevant_stars": 4, "top_k": 10, "prior_ratings": 20, "neighbours": 30, "shrink": 25, "factors": 32, "epochs": 12, "regularization": 5.0, "init_scale": 0.1, "slots_popularity": 3, "slots_item_item": 3, "slots_matrix_factorization": 2, "slots_explorer": 2, "explorer_window": 5, "explorer_recent_chance": 0.8, "explorer_popular_share": 0.1, "max_threads": 2}
