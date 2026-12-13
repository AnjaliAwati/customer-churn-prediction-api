# Change 3.12 to match your own Python version (major.minor).
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install dependencies first so Docker can cache this step.
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Copy only what the API needs.
COPY src/ ./src/
COPY app/ ./app/
COPY models/ ./models/

EXPOSE 10000

# Render sets PORT; fall back to 10000 if it is not set.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000}"]