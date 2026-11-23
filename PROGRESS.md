STATUS: WORKING
CURRENT_MILESTONE: M2
NEXT_STEP: M2 — download HandLandmarker + PoseLandmarker(full) .task files to models/mediapipe/, write scripts/extract_landmarks.py over data/clips.parquet (seek to start..end frames), test 20 clips, time, hand off full run as job.
## Done
- M0 bootstrap: torch MPS=True, mediapipe OK, MLflow /health OK on :5050, docker models gemma3:4B-Q4_K_M + qwen3:8B-Q4_K_M pulled
- M1 data: 9,307 clips / 60 words / 18 signers (exact match); labels.json, split.json (val U1,U2; test U4,U8), DATASET_NOTES.md
## Notes for next session
- Clips are frame ranges inside long videos: data/clips.parquet (clip_id, label, signer, video, start, end, fps_annotated); rebuild with scripts/prepare_data.py.
- Use frame indices (not timestamps); container fps differs slightly from annotated fps in 26 videos.
- 773 annotated videos; one video can yield ~10-17 clips -> decode each video once, slice trials (faster than per-clip seeks).
- Split clips: train 6,312 / val 1,719 / test 1,276. Partial signers U7,U14,U16-U18 (~10 words each).
- MLflow host port is 5050 (AirPlay owns 5000).
- LLM models: ai/gemma3:4B-Q4_K_M, ai/qwen3:8B-Q4_K_M. Host endpoint http://localhost:12434/engines/v1.
- ffmpeg missing: use imageio-ffmpeg in M7. 15 CPU cores, 24 GB RAM.
