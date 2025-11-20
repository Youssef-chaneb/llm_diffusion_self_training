FROM python:3.11-slim 

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv


WORKDIR /app

# Install dependencies
COPY pyproject.toml .
COPY uv.lock ./
RUN uv sync --no-install-project

# Copy code
COPY src/ .

CMD ["sleep", "infinity"]
#CMD ["uv", "run", "python", "train.py"]