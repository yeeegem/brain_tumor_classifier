FROM python:3.11-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:0.11.1 /uv /uvx /bin/

ADD pyproject.toml uv.lock README.md app/ /app/

WORKDIR /app/

RUN uv sync --frozen

ADD models/brain_tumor_classifier.keras brain_tumor_classifier.keras

ENV MODEL_PATH=brain_tumor_classifier.keras
ENV MODEL_VERSION=v1_efficientnetv2s_512
ENV LOGURU_LEVEL=INFO

EXPOSE 8080

ENTRYPOINT ["uv", "run", "fastapi", "run", "/app/serve.py", "--port", "8080"]
