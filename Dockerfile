FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

COPY app ./app
COPY sample_data ./sample_data

# Run as a non-root user with a fixed UID (1000), so a bind-mounted ./workspace can be
# made writable on Linux hosts (see docker-compose.yml). workspace/ holds uploads and runs.
RUN useradd --create-home --uid 1000 appuser && mkdir -p /app/workspace && chown appuser /app/workspace
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

# Keys and endpoint come from the environment (docker compose reads them from .env).
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
