"""Start the app. Usage: python scripts/serve.py [--host HOST] [--port PORT]

It needs the models from python scripts/train.py. Then open http://127.0.0.1:8000.
"""

from __future__ import annotations

import argparse
import sys

import uvicorn

from movie_recommender.app import create_app


def main() -> int:
    parser = argparse.ArgumentParser(description="Start the movie recommender app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    print(f"Open http://127.0.0.1:{args.port} in your browser.")
    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
