# Design decisions

One page on the choices made in this project and their trade-offs. "Owner" marks a choice
made by the project owner; the others were made while building it.

| Date | Decision | Options considered | Why this one |
|---|---|---|---|
| 2026-12-19 | MovieLens 1M (owner) | MovieLens 100K | More users and films; ML-12 will use the same data. |
| 2026-12-19 | Matrix factorization written in NumPy, with a written explanation of how it is built (owner) | a library | Every step can be read and checked; see docs/matrix_factorization.md. |
| 2026-12-19 | A 4th model, the explorer, with 2 of the 10 slots, and the list 3 popularity, 3 item-item, 2 matrix factorization, 2 explorer (owner) | three models only | Owner's design: one popular and one less-rated film in the user's genres. |
| 2026-12-19 | The explorer: every rated film counts as watched; the last 5 films with an 80% chance, otherwise the most-rated genre; "not popular" means outside the 10% most-rated films (owner) | only liked films; the last 3 films; a 50% genre share | Owner's answers. |
| 2026-12-29 | The 20% case uses the user's own most-rated genre (owner) | the most-rated genre over all users | Owner's answer. |
| 2026-12-29 | FastAPI with server-rendered pages, after mock-ups in Streamlit, Gradio, FastAPI and NiceGUI (owner) | Streamlit (the prompt's example), Gradio, NiceGUI | A JSON API and pages from one service. The skills tag "Streamlit" in the prompt became "FastAPI". |
| 2026-12-29 | The UI: cards, a hover popup with the model and the reason, the explorer apart with an explanation popup, a user box with Random user, a genre search, the history on its own tab, light and dark themes (owner) | posters; a model comparison page; an API link per user | Owner's choices; a phone layout is a considered improvement. |
| 2026-12-19 | No hosted demo (owner) | a hosted demo | Local only for now. |
| 2026-12-29 | The 80/20 draw uses a generator seeded by the seed and the user's id | an unseeded draw | Each user always gets the same list, and the scores can be reproduced for ML-12. |
| 2026-12-29 | "Dominant genres" are the genres that appear in most of the last 5 films, ties kept; a film matches if it has all of them, otherwise one | the single most frequent genre | Follows "the combination of genres" in the owner's description. |
| 2026-12-29 | Slot 2 is the less-rated matching film most similar (item-item) to the last 5 films | random; highest average stars | "Similar but not popular": similar to what the user just watched. |
| 2026-12-29 | Per-user temporal split, the 10 latest ratings | one global date; a random split | Every user is tested on what they rated next; a random split would leak the future. |
| 2026-12-29 | A test film is liked at 4 stars or more | any rated film | A suggestion only counts if the user liked it. |
| 2026-12-29 | Item-item predicts stars from the user's 30 most similar rated films, and ranks with each film's 30 nearest films | one neighbourhood for both | Using each film's nearest films for stars gave a worse RMSE (1.048) than popularity, since users seldom rated them; the user's own rated films give 0.961. |
| 2026-12-29 | Alternating least squares for matrix factorization | gradient descent | Each step is an exact ridge solution, so the objective can never rise, which a test checks; no learning rate to choose. |
| 2026-12-29 | The download verifies TLS against `certifi` | the system's certificate list; turning verification off | files.grouplens.org's root (emSign) is missing from some Windows certificate lists; verification stays on everywhere. |
| 2026-12-29 | The saved models keep the item similarity as float16 (20 MB) | float32 (about 60 MB) | The lists are the same after loading; a test checks it on small data. |
| 2026-12-29 | The containers run as root with the data in the project folder, as in ML-03 | a normal user | Simple on Windows and macOS; the README tells Linux users how to take the files back. |

## Trade-offs

- No setting was tuned: the run stays short, and the test set stays unused for choices, at
  the cost of lower scores.
- Matrix factorization is trained for stars, so it predicts them best but ranks worst; the
  list still gives it 2 slots, as the owner chose.
- The app shows models trained on the training split, so the numbers in the README describe
  exactly the lists the app shows.
