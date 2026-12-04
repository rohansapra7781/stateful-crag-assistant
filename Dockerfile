FROM python:3.11-slim

# Prevent Python from writing .pyc files and buffer logs for Railway/Docker
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first so Docker caches this layer when you edit code
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app/, faiss_index/, and data/ into /app 
COPY . .

EXPOSE 8000

# Use sh -c so Railway's dynamic $PORT expands properly (defaults to 8000 locally)
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]