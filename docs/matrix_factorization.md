# How the matrix factorization works

The code is in [`src/movie_recommender/matrix_factorization.py`](../src/movie_recommender/matrix_factorization.py).
This page explains what it computes, in what order, and how each part can be checked.

## 1. The model

Every user `u` and every film `i` gets a short list of numbers, learned from the ratings:

| Symbol | Shape | Meaning |
|---|---|---|
| `mu` | one number | the average of all training ratings (fixed, not learned) |
| `b_u` | one per user | how far user `u` rates above (or below) average |
| `b_i` | one per film | how far film `i` is rated above (or below) average |
| `p_u` | `factors` numbers per user (32) | the user's hidden traits |
| `q_i` | `factors` numbers per film (32) | the film's hidden traits |

The predicted stars are

```
r̂(u, i) = mu + b_u + b_i + p_u · q_i
```

where `p_u · q_i` is the dot product: the sum of the 32 products `p_u[k] · q_i[k]`. When a
user's traits and a film's traits point the same way, the prediction rises. The traits
are not named in advance; training finds whatever patterns explain the ratings (often
something like "action", "family" or "art house", but nothing forces that).

In the code these are `self.mu`, `self.user_bias` (6,040 numbers), `self.item_bias`
(3,706), `self.P` (6,040 × 32) and `self.Q` (3,706 × 32).

## 2. What training minimises

```
L = Σ over training ratings (r − r̂)²  +  λ · (Σ b_u² + Σ ‖p_u‖² + Σ b_i² + Σ ‖q_i‖²)
```

The first part is the squared error. The second part, with `λ` = `regularization` in
`config.py`, keeps the learned numbers small, so the model cannot memorise users with
few ratings. `objective()` in the code computes exactly this `L`.

## 3. Alternating least squares, step by step

`L` is hard to minimise for all values at once, but easy for one side at a time:

1. **Start:** `P` and `Q` are small random numbers (normal, standard deviation
   `init_scale`, drawn with the fixed `seed`); every bias is 0.
2. **Users' step:** hold every film's `b_i` and `q_i` fixed. For one user, the error only
   depends on that user's own `b_u` and `p_u`, and it is an ordinary ridge regression:
   - one row per film the user rated: `X = [1, q_i]` (33 columns),
   - the target is what the films do not already explain: `y = r − mu − b_i`,
   - the best `w = [b_u, p_u]` solves `(XᵀX + λ·I) w = Xᵀy`.

   `_solve_side()` does this for every user with `np.linalg.solve`.
3. **Films' step:** the same with the roles swapped: rows `[1, p_u]` for the users who
   rated the film, target `r − mu − b_u`, solution `w = [b_i, q_i]`.
4. **Repeat** steps 2 and 3 `epochs` times (12).

Each step finds the exact minimum of `L` for the values it changes, keeping the rest
fixed, so **`L` can never go up** from one step to the next. The code records `L` after
every epoch in `self.history`.

## 4. Using the model

- **Predicted stars** (`predict()`, used for RMSE): `r̂`, clipped to the 1 to 5 range.
- **Ranking** (`scores()`): `r̂` for every film for one user, as `mu + b_u + b_i + Q · p_u`;
  the app removes films the user already rated and takes the highest.

## 5. How to check it for mistakes

| Check | Where |
|---|---|
| `L` never rises over the epochs | test `test_als_objective_never_rises` |
| One users' step gives the same answer as NumPy's general least-squares solver on the stacked ridge problem | test `test_user_step_matches_a_direct_ridge_solution` |
| On a tiny made-up dataset whose ratings come from known traits, the model predicts held-out ratings well | test `test_matrix_factorization_recovers_a_made_up_pattern` |
| The same seed gives exactly the same model | test `test_matrix_factorization_is_reproducible` |
| On MovieLens 1M, the training RMSE falls every epoch, and the test RMSE is reported in `reports/metrics.md` | `python scripts/train.py` |

## 6. Settings and their effect

| Setting (`config.py`) | Default | Larger means |
|---|---|---|
| `factors` | 32 | more traits per user and film: more detail, more risk of overfitting, slower |
| `epochs` | 12 | more alternating steps: `L` keeps falling, but more slowly |
| `regularization` | 5.0 | smaller learned values: less overfitting, less detail |
| `init_scale` | 0.1 | larger random starting values |
