# Real-time API: FastAPI + ONNX Runtime (CPU). The champion model is baked in at build time.
# Build context = repo root (copies config.yaml, src/signs, models/champion).
FROM python:3.11-slim
WORKDIR /app
COPY api/requirements.txt /app/api/requirements.txt
RUN pip install --no-cache-dir -r /app/api/requirements.txt
COPY config.yaml /app/config.yaml
COPY src/signs /app/signs
COPY models/champion /app/models/champion
COPY api/app /app/api/app
RUN mkdir -p /app/data
ENV SIGNS_ROOT=/app PYTHONPATH=/app PYTHONUNBUFFERED=1 TTS_URL=http://tts:8001
EXPOSE 8000
CMD ["uvicorn", "api.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
