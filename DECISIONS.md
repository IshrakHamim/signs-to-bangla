# Decisions

- 2026-11-24 MLflow is published on host port 5050 (container 5000) — macOS AirPlay Receiver (ControlCenter) already listens on 5000.
- 2026-11-24 MLflow image ghcr.io/mlflow/mlflow:v3.18.0 — matches the mlflow 3.18.0 client installed by uv.
- 2026-11-24 LLM candidates ai/qwen3:8B-Q4_K_M and ai/gemma3:4B-Q4_K_M (Docker Hub GGUF, llama.cpp backend) — 4B–9B multilingual instruct models that fit in 24 GB RAM.
- 2026-11-24 ffmpeg is not installed; use the imageio-ffmpeg binary when M7 needs it — no sudo/brew needed.
- 2026-11-24 Clips = trial frame ranges from `output1.json` (not the .txt ranges) — JSON is the parsed, tight interval and totals exactly 9,307.
- 2026-11-24 Validation signers U1, U2 = random.Random(42).sample of full signers (≥500 clips, excluding U4/U8) — deterministic; partial signers (U7, U14, U16–U18) cover ≤10 words.
- 2026-11-24 Bangla labels uncertain/normalised: W2 আত্মীয় (PDF glyphs broken), W111 যমজ (PDF জমজ; standard spelling), W1 বাবা (PDF বাবা/আব্বা), W8 দাদা and W9 দাদী (PDF also নানা/নানী), W5 বউ, W43 বরই, W219 বালতি — chose the single most common form.
- 2026-11-24 Unannotated videos U13W351F, U14W351F, U6W43F, U2W50F are ignored — no trial boundaries exist for them.
- 2026-11-24 MediaPipe float16 `latest` hand_landmarker.task and pose_landmarker_full.task from storage.googleapis.com/mediapipe-models — the official Tasks models, same files for the browser in M7.
- 2026-11-24 Landmarks stored raw (image coords) per clip as hands(T,2,21,3)/hand_mask/pose(T,9,3)/pose_mask; normalisation happens in features.py (M3) — one extraction serves any feature change.
- 2026-11-24 Fresh landmarkers per clip, clip frames = start..end inclusive — no tracking state leaks between trials of the same video.
- 2026-11-24 Features: x multiplied by frame aspect (W/H, cached per video in data/video_aspect.json) before shoulder normalisation; centre/width are per-clip medians over pose frames — square units across 16:9 and 4:3 videos and the webcam; robust to pose jitter.
- 2026-11-24 Feature vector 281 = body-frame hands 126 + pose 27 + hand-local 126 + 2 presence flags; absent hands are zero and gap-filled from neighbours before resampling so interpolation never blends with zeros.
- 2026-11-24 Speed augmentation is a non-uniform time warp (u^γ, γ∈[0.8,1.25]) plus ≤10% end trim — a uniform speed change cancels out when every clip is resampled to 64 frames.
- 2026-11-24 Transformer uses pre-norm layers, GELU, learned positional embedding, no padding mask (fixed 64 frames) — standard stable setup; nested-tensor fast path off for ONNX export.
- 2026-11-24 Held-out (120 ep, 2.4 s/epoch) and final runs took < 3 min each, so they ran in the foreground instead of as overnight jobs (rule: 2–8 min commands run foreground).
- 2026-11-24 ONNX via legacy TorchScript exporter (dynamo=False): onnxscript not installed and not needed; parity 3.3e-6. Registered with save_as_external_data=False so model.onnx is one self-contained file.
