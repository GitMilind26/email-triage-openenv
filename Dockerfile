# ---- Builder stag ----
FROM python:3.11-slim AS builder

WORKDIR /app
COPY pyproject.toml .
COPY src/ ./src/

RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir pydantic fastapi "uvicorn[standard]" openai httpx pyyaml \
 && pip install --no-cache-dir -e .

# ---- Runtime stage ----
FROM python:3.11-slim

# Hugging Face Spaces runs as non-root uid 1000
RUN useradd -m -u 1000 appuser
WORKDIR /app

COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin/uvicorn /usr/local/bin/uvicorn
COPY src/        ./src/
COPY server.py  
COPY openenv.yaml .
COPY scripts/    ./scripts/
COPY README.md   .

RUN chown -R appuser:appuser /app
USER appuser

# HF Spaces expects port 7860
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')"

ENV PYTHONPATH=/app/src

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
