STATUS: JOB
CURRENT_MILESTONE: M0
NEXT_STEP: Read .overnight/last_job.txt + tail of its log; confirm `docker model list` shows ai/gemma3:4B-Q4_K_M and/or ai/qwen3:8B-Q4_K_M; re-check MPS True and `curl -s localhost:5050/health`; then mark M0 done, commit "M0: bootstrap", and stop.
## Done
- (none yet) M0 in progress: venv + deps installed (torch 2.15 MPS=True, mediapipe 1.2.3, mlflow 3.18), MLflow up on :5050
## Notes for next session
- Dataset already extracted in data/raw/ (W*-* folders + BdSLW60.pdf); marker data/raw/.extracted exists.
- MLflow host port is 5050 (AirPlay owns 5000); config.yaml mlflow.tracking_uri updated.
- LLM pulls ~8 MB/s; job pulls gemma3 4B (3.3 GB) then qwen3 8B. Pull logs: logs/pull_*.log.
- ffmpeg missing: use imageio-ffmpeg in M7. 15 CPU cores, 24 GB RAM.
