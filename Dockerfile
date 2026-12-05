# syntax=docker/dockerfile:1
# Production container. No network at runtime; stdlib-only; pinned base.
FROM python:3.12-slim

# Deterministic, no bytecode caches, no pip needed.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Copy source + sample data (no dependency installation required).
COPY src ./src
COPY examples ./examples

# Run as non-root.
RUN useradd --create-home --uid 10001 appuser && chown -R appuser /app
USER appuser

ENTRYPOINT ["python", "-m", "yubi_voice_safety"]
# One-command end-to-end on sample evaluation data.
CMD ["audit", "examples/sample_calls.jsonl", "--format", "text"]
