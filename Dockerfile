# ─────────────────────────────────────────────────────────────────────────────
# Enterprise RAG System — Dockerfile
# Multi-stage build: keeps production image lean
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11.9-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# ── Production Stage ──────────────────────────────────────────────────────────
FROM python:3.11.9-slim

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /root/.local /root/.local

# Copy application code
COPY *.py ./
COPY tests/ tests/

# Create non-root user for security
RUN addgroup --system raggroup && adduser --system --group raguser
RUN mkdir -p logs && chown -R raguser:raggroup /app
USER raguser

ENV PATH=/root/.local/bin:$PATH
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
  CMD python -c "import httpx; httpx.get('http://localhost:8000/v1/health').raise_for_status()"

CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
