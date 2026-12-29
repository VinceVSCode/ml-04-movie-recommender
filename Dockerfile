# Keep this file to what a local run on another machine needs.
FROM python:3.13-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY scripts ./scripts

EXPOSE 8000

CMD ["python", "scripts/serve.py", "--host", "0.0.0.0"]
