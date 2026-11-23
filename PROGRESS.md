STATUS: JOB
CURRENT_MILESTONE: M2
NEXT_STEP: M2 — job ran scripts/extract_landmarks.py (all 9,307 clips). Check .overnight/last_job.txt + tail -n 40 of its log; verify data/landmarks/manifest.parquet ok-rate >= 98% and hand_rate recorded (rerun job.sh if short), then record numbers here, commit "M2: ...", next M3.
## Done
- M0 bootstrap: torch MPS=True, mediapipe OK, MLflow /health OK on :5050, docker models gemma3:4B-Q4_K_M + qwen3:8B-Q4_K_M pulled
- M1 data: 9,307 clips / 60 words / 18 signers (exact match); labels.json, split.json (val U1,U2; test U4,U8), DATASET_NOTES.md
## Notes for next session
- Clips are frame ranges inside long videos: data/clips.parquet (clip_id, label, signer, video, start, end inclusive); rebuild with scripts/prepare_data.py.
- M2 test: 400 clips in 43 s on 14 workers, 100% ok, mean hand_rate 0.91; full run est. ~17 min.
- Landmark npz: hands(T,2,21,3) f16, hand_mask(T,2), pose(T,9,3) f16 (POSE_POINTS), pose_mask(T); raw image coords, unmirrored; slot 0 = image-left hand (signs/features.py assign_hands).
- Manifest: data/landmarks/manifest.parquet (clip_id,label,signer,n_frames,hand_rate,slot0/1_rate,pose_rate,ok). Failures: logs/landmark_failures.jsonl.
- MediaPipe models: models/mediapipe/hand_landmarker.task, pose_landmarker_full.task (float16 latest).
- MLflow host port is 5050 (AirPlay owns 5000).
- LLM models: ai/gemma3:4B-Q4_K_M, ai/qwen3:8B-Q4_K_M. Host endpoint http://localhost:12434/engines/v1.
- ffmpeg missing: use imageio-ffmpeg in M7. 15 CPU cores, 24 GB RAM.
