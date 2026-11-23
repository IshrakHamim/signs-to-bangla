STATUS: JOB
CURRENT_MILESTONE: M9
NEXT_STEP: M9 — read .overnight/last_job.txt + tail -n 40 of its log (precompute job, ~40-70 min); check cache rows (sqlite3 data/sentence_cache.sqlite 'select count(*) from sentences' ≈3600); then README, run all tests, docker compose down, MORNING_REPORT.md, git tag v1.0, STATUS: ALL_DONE.
## Done
- M0 bootstrap: torch MPS=True, mediapipe OK, MLflow /health OK on :5050, docker models gemma3:4B-Q4_K_M + qwen3:8B-Q4_K_M pulled
- M1 data: 9,307 clips / 60 words / 18 signers (exact match); labels.json, split.json (val U1,U2; test U4,U8), DATASET_NOTES.md
- M2 landmarks: 9,307/9,307 clips ok (100%), mean hand_rate 0.870, 665 clips hand_rate<0.5, 15 min on 14 workers; frames/clip median 32 (6–164)
- M3 model: held-out test U4+U8 acc 0.864 / top5 0.951 (val U1+U2 0.822, best epoch 21, early stop 41); final 18-signer model 24 epochs; ONNX parity 3.3e-6, CPU 0.66 ms p50; registered bdsl-landmarks v2 @champion
- M4 backend: FastAPI WS /ws/stream + REST; segmenter, state machine, ONNX classify ~1-4 ms; simulate.py OK (বাবা, চা → 4 options → speak); 32 tests pass
- M5 LLM: gemma3:4B picked over qwen3:8B (logs/compare_llms.txt); /api/sentences uncached ~0.9 s, cached <3 ms, dead endpoint -> fallback 4 ms; 44 tests pass
- M6 TTS: mms-tts-ben CPU 0.16–0.21 s/sentence (logs/tts_times.txt), WAV 16 kHz cached tts/cache/<sha1>.wav; API pre-synthesises 4 options in parallel (~0.7 s); simulate fetches 4 valid WAVs; 48 tests pass
- M7 web: index.html/app.js/fingers.js/style.css; MediaPipe tasks-vision 1.2.3 GPU→CPU fallback; Playwright e2e (fake camera → word, Demo বাবা+চা → speak, 0 console errors); speech start 0.49 s; 50 tests pass
- M8 compose: web/api/tts/mlflow all healthy (api waits tts, web waits api); LLM via models: (source llm ~1.1 s in container); make simulate + Playwright e2e pass on :8080; down clean; 55 tests pass
## Notes for next session
- Clips are frame ranges inside long videos: data/clips.parquet (clip_id, label, signer, video, start, end inclusive); rebuild with scripts/prepare_data.py.
- Model input: clip_features(hands,hand_mask,pose,pose_mask,aspect=W/H,seq_len=64) -> (64,281); ONNX in 'features' out 'logits'; models/champion/{model.onnx,labels.json,meta.json}.
- Landmark npz: hands(T,2,21,3) f16, hand_mask(T,2), pose(T,9,3) f16 (POSE_POINTS), pose_mask(T); raw image coords, unmirrored; slot 0 = image-left hand (signs/features.py assign_hands).
- Manifest: data/landmarks/manifest.parquet (clip_id,label,signer,n_frames,hand_rate,slot0/1_rate,pose_rate,ok). Failures: logs/landmark_failures.jsonl.
- MediaPipe models: models/mediapipe/hand_landmarker.task, pose_landmarker_full.task (float16 latest).
- API: `make api` (uvicorn :8000, run from root); `make demo` writes web/demo (gitignored); `make simulate`. Session is pure sync (state.py); main.py runs generation as a task via take_generation_request/on_options.
- LLM: config llm.model ai/gemma3:4B-Q4_K_M; env LLM_URL/LLM_MODEL override (wire via compose models: endpoint_var/model_var in M8). Cold load ~10 s, API warms at startup.
- TTS: `make tts` (:8001, needs `make tts-model` once); POST /tts, GET /tts/audio/<sha1>.wav, /tts/speak?text=, /tts/health. Env TTS_URL (API→TTS, compose http://tts:8001), TTS_MODEL_DIR/TTS_CACHE_DIR. tts/Dockerfile needs build context = repo root (copies config.yaml); not built yet (M8). WS error events with source:"tts" = text-only mode.
- Compose: only :8080 + :5050 published; api mounts ./data (sentence cache shared with host scripts), tts cache = named volume; `make up` = web-vendor+demo+build; make simulate -> :8080, simulate-dev -> :8000.
- Web: `make web-vendor` (fills gitignored web/vendor, web/models), `make web-dev` (nginx container :8080 → host api/tts), `make test-video` (docs/test_clip.y4m), `make e2e` (skips if :8080 down). 15 CPU cores, 24 GB RAM.
- Precompute: scripts/precompute_sentences.py (--limit N for timing); ~0.6 s/item at 2 concurrent, ~5% fall back (not cached).
