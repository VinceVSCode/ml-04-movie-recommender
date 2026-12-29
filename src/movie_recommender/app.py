"""The FastAPI app: a JSON API and two pages, Suggestions and Rating history.

Run it with: python scripts/serve.py   (then open http://127.0.0.1:8000)
It loads the models that scripts/train.py saved in models/.
"""

from __future__ import annotations

import random
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from movie_recommender import __version__
from movie_recommender.config import Settings
from movie_recommender.recommender import Recommender, Suggestion

HERE = Path(__file__).resolve().parent
MODEL_LABELS = {
    "popularity": "Popularity",
    "item-item": "Item-item",
    "matrix factorization": "Matrix factorization",
    "explorer": "Explorer",
}
MODEL_INFO = {
    "popularity": "The most-rated films, the same for everyone.",
    "item-item": "Films that the people who rated yours the way you did also rated highly.",
    "matrix factorization": "Hidden traits learned from all ratings; your predicted stars.",
}
EXPLORER_INFO = (
    "The explorer picks 2 films in your genres. With an 80% chance it uses the genres that "
    "appear most in your last 5 rated films, otherwise your most-rated genre. The first film "
    "is the most-rated film with those genres; the second is one outside the 10% most-rated "
    "films, the closest to your last films. With no ratings, it shows a top-rated and a "
    "popular film instead."
)


def create_app(settings: Settings | None = None, recommender: Recommender | None = None) -> FastAPI:
    settings = settings or Settings()
    app = FastAPI(title="Movie recommender", version=__version__)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    state: dict[str, Recommender | None] = {"model": recommender}

    def model() -> Recommender:
        if state["model"] is None:
            path = settings.model_dir / "recommender.npz"
            if not path.exists():
                raise HTTPException(
                    503, "No trained models yet: run python scripts/train.py first."
                )
            state["model"] = Recommender.load(settings.model_dir, settings)
        found = state["model"]
        assert found is not None
        return found

    def number(rec: Recommender, user: int | None) -> int | None:
        if user is None:
            return None
        u = rec.user_number(user)
        if u is None:
            raise HTTPException(
                404, f"There is no user {user}. Users are numbered 1 to {rec.parts.users[-1]}."
            )
        return u

    def film(rec: Recommender, item: int) -> dict[str, Any]:
        p = rec.parts
        return {
            "title": p.titles[item],
            "genres": p.genres[item],
            "average": round(float(p.average[item]), 1),
            "ratings": int(p.counts[item]),
        }

    def card(rec: Recommender, s: Suggestion) -> dict[str, Any]:
        return {
            **film(rec, s.item),
            "model": s.model,
            "label": MODEL_LABELS[s.model],
            "info": MODEL_INFO.get(s.model, EXPLORER_INFO),
            "reason": s.reason,
        }

    def genre_or_none(rec: Recommender, genre: str | None) -> str | None:
        if not genre or not genre.strip():
            return None
        names = {g.lower(): g for g in rec.genre_names}
        if genre.strip().lower() not in names:
            raise HTTPException(
                422, f"Unknown genre {genre!r}. Genres: {', '.join(rec.genre_names)}."
            )
        return names[genre.strip().lower()]

    # --- the JSON API ---------------------------------------------------------------

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/genres")
    def genres() -> list[str]:
        return model().genre_names

    @app.get("/api/random-user")
    def random_user() -> dict[str, int]:
        return {"user": int(random.choice(model().parts.users))}

    @app.get("/api/users/{user}/suggestions")
    def api_suggestions(user: int, genre: str | None = None) -> dict[str, Any]:
        rec = model()
        chosen = genre_or_none(rec, genre)
        return {
            "user": user,
            "genre": chosen,
            "suggestions": [card(rec, s) for s in rec.recommend(number(rec, user), chosen)],
        }

    @app.get("/api/new-user/suggestions")
    def api_new_user(genre: str | None = None) -> dict[str, Any]:
        rec = model()
        chosen = genre_or_none(rec, genre)
        return {
            "user": None,
            "genre": chosen,
            "suggestions": [card(rec, s) for s in rec.recommend(None, chosen)],
        }

    @app.get("/api/users/{user}/history")
    def api_history(user: int) -> dict[str, Any]:
        rec = model()
        rows = rec.history(number(rec, user))
        return {
            "user": user,
            "ratings": [
                {
                    "title": r.title,
                    "genres": r.genres,
                    "stars": int(r.rating),
                    "rated_on": _day(int(r.timestamp)),
                }
                for r in rows.itertuples()
            ],
        }

    # --- the pages -------------------------------------------------------------------

    def page_user(rec: Recommender, user: str | None) -> tuple[int | None, str | None, bool]:
        """(user id, error, is new user) from the user box."""
        if user is None or user.strip() == "":
            return int(rec.parts.users[0]), None, False
        if user.strip().lower() == "new":
            return None, None, True
        try:
            value = int(user)
        except ValueError:
            return None, f"{user!r} is not a user number.", False
        if rec.user_number(value) is None:
            return (
                None,
                f"There is no user {value}. Users are numbered 1 to {rec.parts.users[-1]}.",
                False,
            )
        return value, None, False

    @app.get("/", response_class=HTMLResponse)
    def suggestions_page(request: Request, user: str | None = None, genre: str | None = None):
        rec = model()
        user_id, error, new = page_user(rec, user)
        chosen = None
        if genre and genre.strip():
            names = {g.lower(): g for g in rec.genre_names}
            chosen = names.get(genre.strip().lower())
            if chosen is None:
                error = f"No genre called {genre!r}. Try one from the list."
        cards: list[dict[str, Any]] = []
        if not error:
            listed = rec.recommend(None if new else rec.user_number(user_id), chosen)
            cards = [card(rec, s) for s in listed]
        return templates.TemplateResponse(
            request,
            "suggestions.html",
            {
                "tab": "suggestions",
                "user": "new" if new else user_id,
                "genre": chosen or "",
                "genres": rec.genre_names,
                "error": error,
                "main": [c for c in cards if c["model"] != "explorer"],
                "explore": [c for c in cards if c["model"] == "explorer"],
                "explorer_info": EXPLORER_INFO,
                "version": __version__,
            },
        )

    @app.get("/history", response_class=HTMLResponse)
    def history_page(request: Request, user: str | None = None):
        rec = model()
        user_id, error, new = page_user(rec, user)
        rows: list[dict[str, Any]] = []
        if not error and not new:
            frame = rec.history(rec.user_number(user_id))
            rows = [
                {
                    "title": r.title,
                    "genres": r.genres,
                    "stars": int(r.rating),
                    "rated_on": _day(int(r.timestamp)),
                }
                for r in frame.itertuples()
            ][::-1]
        return templates.TemplateResponse(
            request,
            "history.html",
            {
                "tab": "history",
                "user": "new" if new else user_id,
                "genre": "",
                "genres": rec.genre_names,
                "error": error,
                "rows": rows,
                "window": settings.explorer_window,
                "version": __version__,
            },
        )

    @app.get("/random")
    def random_page(tab: str = Query("suggestions")) -> RedirectResponse:
        target = "/history" if tab == "history" else "/"
        return RedirectResponse(f"{target}?user={random_user()['user']}", status_code=303)

    @app.exception_handler(HTTPException)
    async def errors(request: Request, error: HTTPException):
        if request.url.path.startswith("/api") or request.url.path == "/health":
            return JSONResponse({"detail": error.detail}, status_code=error.status_code)
        return HTMLResponse(
            f"<p>{escape(str(error.detail))}</p><p><a href='/'>Back to the suggestions</a></p>",
            status_code=error.status_code,
        )

    return app


def _day(timestamp: int) -> str:
    return datetime.fromtimestamp(timestamp, UTC).strftime("%Y-%m-%d")
