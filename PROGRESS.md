STATUS: WORKING
CURRENT_MILESTONE: M1
NEXT_STEP: M1 — inspect data/raw/ structure (W*-* folders), write DATASET_NOTES.md, data/labels.json (Bangla words), data/split.json; log clip/word/signer counts vs 9,307/60/18.
## Done
- M0 bootstrap: torch MPS=True, mediapipe OK, MLflow /health OK on :5050, docker models gemma3:4B-Q4_K_M + qwen3:8B-Q4_K_M pulled
## Notes for next session
- Dataset already extracted in data/raw/ (W*-* folders + BdSLW60.pdf); marker data/raw/.extracted exists.
- MLflow host port is 5050 (AirPlay owns 5000); config.yaml mlflow.tracking_uri updated.
- LLM models in Docker Model Runner: ai/gemma3:4B-Q4_K_M (2.3 GiB), ai/qwen3:8B-Q4_K_M (4.7 GiB).
- ffmpeg missing: use imageio-ffmpeg in M7. 15 CPU cores, 24 GB RAM.
