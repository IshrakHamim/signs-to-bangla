# Decisions

- 2026-11-24 MLflow is published on host port 5050 (container 5000) — macOS AirPlay Receiver (ControlCenter) already listens on 5000.
- 2026-11-24 MLflow image ghcr.io/mlflow/mlflow:v3.18.0 — matches the mlflow 3.18.0 client installed by uv.
- 2026-11-24 LLM candidates ai/qwen3:8B-Q4_K_M and ai/gemma3:4B-Q4_K_M (Docker Hub GGUF, llama.cpp backend) — 4B–9B multilingual instruct models that fit in 24 GB RAM.
- 2026-11-24 ffmpeg is not installed; use the imageio-ffmpeg binary when M7 needs it — no sudo/brew needed.
