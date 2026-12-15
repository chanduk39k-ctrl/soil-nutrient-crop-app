FROM python:3.13-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api/ ./api/
COPY ml/ ./ml/
COPY ocr_parser/ ./ocr_parser/
COPY data/ ./data/
COPY scripts/ ./scripts/

RUN python -c "from ml.pipeline import train_and_evaluate; train_and_evaluate()" \
    && mkdir -p data/uploads artifacts \
    && chmod -R 777 artifacts data

EXPOSE 8000
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
