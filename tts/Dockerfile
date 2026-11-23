# Bangla TTS service: facebook/mms-tts-ben (VITS) on CPU. Model files are baked in at build time,
# so the container runs with the internet switched off (HF_HUB_OFFLINE=1).
FROM python:3.11-slim
WORKDIR /app
COPY tts/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN python -c "from huggingface_hub import snapshot_download; \
snapshot_download('facebook/mms-tts-ben', local_dir='/models/mms-tts-ben', \
allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model'])"
COPY config.yaml /app/config.yaml
COPY tts/app.py /app/tts/app.py
ENV SIGNS_ROOT=/app TTS_MODEL_DIR=/models/mms-tts-ben TTS_CACHE_DIR=/cache \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
EXPOSE 8001
CMD ["uvicorn", "tts.app:app", "--host", "0.0.0.0", "--port", "8001"]
