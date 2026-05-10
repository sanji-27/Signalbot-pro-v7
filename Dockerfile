FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefer-binary -r requirements.txt

COPY . .
RUN mkdir -p logs

EXPOSE 8000

CMD ["sh", "-c", "gunicorn main:flask_app --bind 0.0.0.0:${PORT:-8000} --workers 1 --threads 4 --timeout 120"]
