# Signs to Bangla — autonomous build spec

You are building a complete, working, real-time Bangla Sign Language (BdSL) to spoken Bangla system on this Mac, unattended. The owner is asleep. Read this whole file once at the start of the project. In later sessions, read `CLAUDE.md` and `PROGRESS.md` first and only the sections of this file you need.

## Start here: who started you?

Run `echo $OVERNIGHT_RUNNER`.

- **It prints `1`:** the runner script started you. Skip this section and follow section 0 onwards.
- **It prints nothing:** the owner pasted this into the VS Code chat. Do not build the project in this chat, because a chat cannot resume by itself after a usage limit. Do exactly this instead:
  1. Run `chmod +x overnight.sh && ./overnight.sh --check`.
  2. If the check reports anything missing, show the owner the exact fixes from its output (and point to `SETUP.md`), then stop. When they say it's fixed, run the check again.
  3. If the check passes, start the runner in its own Terminal window so it keeps going even if VS Code closes:
     `osascript -e "tell application \"Terminal\" to do script \"cd '$(pwd)' && ./overnight.sh\""`
     If that command is refused, tell the owner to open Terminal and run `cd <this folder> && ./overnight.sh` themselves.
  4. Tell the owner in 3 short lines: the build is running in the Terminal window (don't close it), keep the Mac plugged in with the lid open, and the Mac shuts itself down when the build is finished (read `MORNING_REPORT.md`, or `PROGRESS.md` if it isn't finished). Then stop.

---

## 0. How you work (rules that apply to every session)

### 0.1 Autonomy
- Never ask the user a question and never wait for confirmation. When there is a choice, pick the recommended or most standard option, then write one line about it in `DECISIONS.md` (`- <date> <decision> — <reason>`).
- If something truly needs the user (missing credentials, Docker Desktop not running, a permission you cannot get), write the exact fix in `NEEDS_USER.md`, then continue with every other task that does not depend on it. Set `STATUS: BLOCKED` only when no useful work is left.
- If a command is refused by the permission system, try a safer equivalent. If there is none, log it in `NEEDS_USER.md` and move on.

### 0.2 Sessions and progress
- `PROGRESS.md` is your memory between sessions. Keep it under 60 lines, in exactly this shape:

```
STATUS: WORKING | JOB | BLOCKED | ALL_DONE
CURRENT_MILESTONE: M<n>
NEXT_STEP: <one concrete next action>
## Done
- M0 ... (one line per finished milestone, with its key result)
## Notes for next session
- <at most 10 short lines: paths, numbers, gotchas>
```

- Work one milestone per session. When a milestone's "Done when" checks pass: update `PROGRESS.md`, `git add -A && git commit -m "M<n>: <summary>"`, then end your turn with a 3-line summary. A fresh session will start the next milestone with a clean, cheap context.
- If git has no identity, set a local one: `git config user.name "Signs to Bangla" && git config user.email "build@local"`. Never `git push`.

### 0.3 Long jobs (anything expected to take more than 8 minutes)
Background processes you start are killed when your session ends, so never leave a long job running in the background. When the environment variable `OVERNIGHT_RUNNER=1` is set (check with `echo $OVERNIGHT_RUNNER`), use this hand-off:

1. First test the job on a tiny subset in the foreground and time it.
2. Write the full command(s) to `.overnight/job.sh` (bash, `set -e`, `cd` to the project root first). The job must be resumable: skip work already done, write outputs atomically, print progress lines every few minutes.
3. Set `STATUS: JOB` and a precise `NEXT_STEP` in `PROGRESS.md`, commit, and end your turn.
4. The runner script executes the job on the Mac with no Claude involvement, then starts a new session and tells you where the job's log and exit code are. Read only `.overnight/last_job.txt` and the last 40 lines of the log.

If `OVERNIGHT_RUNNER` is not set (you are in an interactive chat), run long jobs yourself in the foreground in chunks of under 10 minutes each.

Commands that take 2 to 8 minutes: run them yourself with a longer tool timeout.

### 0.4 Spend as few tokens as possible
- Do not spawn subagents. You (Opus) write, review and run everything yourself.
- Never print large outputs. Redirect installs, builds and training output to files under `logs/` and look at `tail -n 20`. Use `head`, `tail`, `grep`, `wc` instead of opening big files.
- Do not re-read a file you just wrote. Edit files with small, targeted changes instead of rewriting them.
- Use the internet only to download packages, models and the dataset. Solve errors from local `--help`, error messages and installed package source before searching the web.
- Test on small subsets first; run full-size work only as jobs.

### 0.5 Use the Mac's own compute, fully
- Training on the Apple GPU (PyTorch MPS, with `PYTORCH_ENABLE_MPS_FALLBACK=1`). Data loading and landmark extraction in parallel across `os.cpu_count() - 1` processes.
- The LLM and text-to-speech run locally (Docker Model Runner and a local TTS model). No cloud AI APIs anywhere.
- At runtime the whole system must work with the internet switched off.

### 0.6 Safety
- Stay inside this project folder. Never use `sudo`. Never delete or modify anything outside this folder. Never touch `~/.ssh`, `~/.aws`, `~/.claude` or other credentials (reading `~/.kaggle/kaggle.json` through the Kaggle CLI is fine).
- Do not commit data, landmark arrays, model caches or the MLflow store (the dataset licence forbids redistribution). Keep them in `.gitignore`.

### 0.7 Quality loop
After writing each module, review your own diff once before running anything (`git diff --stat`, then the changed files): does it follow the spec and section 2, are edge cases handled, do the interfaces match the existing code, are there no network calls at runtime except to the local LLM and TTS, do the tests actually test something? Fix what you find, then run the tests. Log one line per module in `logs/reviews.md`.

---

## 1. The product

A person signs BdSL words in front of the laptop webcam. The system:

1. Shows each recognised word as soon as the person lowers their hands (Bangla text, large).
2. When the person rests their hands for about 2 seconds, generates 4 short, natural Bangladeshi Bangla sentences from the words (for example বাবা + ভাত → "বাবা, আমি ভাত খাব।", "বাবা, তুমি কি ভাত খেয়েছ?", "বাবা, আমাকে ভাত দাও।", "বাবা ভাত খাচ্ছে।").
3. The person holds up 1, 2, 3 or 4 fingers to choose. The chosen sentence is shown large and spoken aloud. An open palm (5 fingers) gives 4 new options; a fist starts over.

It must feel fast: a word within 300 ms of lowering the hands, cached sentence options instantly, uncached options within about 3 s, speech starting within 500 ms of the choice. Everything runs locally and starts with `docker compose up`.

---

## 2. Fixed technical decisions (do not re-debate these)

| Area | Decision |
| --- | --- |
| Python | 3.11, managed with `uv` (`uv venv`, `uv pip install`, `uv run`) |
| Dataset | BdSLW60 from Kaggle (60 words, about 9,307 sign instances, 18 signers U1 to U18). **No Kaggle credentials exist on this Mac and none are needed**: the runner's first job downloads it anonymously and unzips it into `data/raw/` (marker file `data/raw/.extracted`). If the marker is missing, re-run that download as a job: `curl -L -C - -o data/raw/bdslw60.zip https://www.kaggle.com/api/v1/datasets/download/hasaniut/bdslw60` then unzip. Never ask for a Kaggle token |
| Landmarks | MediaPipe **Tasks** `HandLandmarker` (2 hands) and `PoseLandmarker` (full model), the **same `.task` model files** in Python (training) and in the browser (`@mediapipe/tasks-vision`), so training and live input match |
| Features per frame | 2 hands × 21 points × (x, y, z) + 9 upper-body pose points (0, 11, 12, 13, 14, 15, 16, 23, 24) × (x, y, z), plus a presence flag per hand. Hands are assigned left/right by image x position relative to the body centre, not by MediaPipe's handedness label. Frames are processed unmirrored in both training and the browser (only the on-screen video is mirrored with CSS) |
| Normalisation | Centre on the shoulder midpoint, scale by shoulder width. Also add hand-local coordinates (relative to the wrist, scaled by hand size) for finger shape |
| Model | Transformer encoder on landmark sequences: sequence length 64 (resample), d_model 192, 4 layers, 4 heads, FF 384, dropout 0.2, CLS token, 60-way classifier |
| Training | AdamW (lr 1e-3, weight decay 0.05), cosine schedule with 5 warm-up epochs, label smoothing 0.1, batch 64, up to 120 epochs, early stopping (patience 20) on validation accuracy, seed 42 |
| Augmentation | Horizontal flip that also swaps the hands, rotation ±15°, scale 0.9–1.1, shift, speed change 0.8–1.25× by resampling, frame dropout 10%, coordinate noise, randomly hiding one hand for short spans |
| Splits | Test signers U4 and U8 (same as the original paper). Validation: 2 other signers chosen deterministically (log them in `DECISIONS.md`). After this held-out run, train a final model on all 18 signers for the demo, for the best epoch count × 1.1 |
| Tracking | MLflow server in Docker (`http://localhost:5000`, SQLite backend and served artifacts in `./mlflow/`). Log params, metrics, confusion matrix, config. Register model `bdsl-landmarks`; the demo model gets alias `champion` |
| Serving the model | Export to ONNX (opset 17), check parity with PyTorch (max abs diff < 1e-4), run with `onnxruntime` on CPU inside Docker |
| LLM | Docker Model Runner on the Mac's GPU, declared in `docker-compose.yml` with the top-level `models:` element. Containers get the endpoint through `endpoint_var`/`model_var` (fallback `http://model-runner.docker.internal/engines/v1`); host scripts use `http://localhost:12434/engines/v1` (enable with `docker desktop enable model-runner --tcp=12434` if needed). Candidate models: a 4B to 9B multilingual instruct model such as Qwen3 8B or Gemma (check what `docker model` offers). Turn thinking off (for Qwen3, append `/no_think` and strip any `<think>` block) |
| TTS | `facebook/mms-tts-ben` (VITS) with `transformers` on CPU, in its own container, model files baked into the image at build time. Fixed seed. Cache audio by SHA-1 of the text. If the tokenizer needs romanisation (`tokenizer.is_uroman`), install `uroman` |
| API | FastAPI + Uvicorn, one WebSocket for the live stream |
| Frontend | One static page (HTML + vanilla JS + CSS), served by nginx, which also reverse-proxies `/api`, `/ws` and `/tts` so everything is same-origin on `http://localhost:8080`. MediaPipe JS, its WASM files and the `.task` models are vendored into `web/vendor` and `web/models` so the page works offline |
| Sentence cache | SQLite (`data/sentence_cache.sqlite`), key = word ids joined by `-` |

Licences to state in the README: BdSLW60 is CC BY-NC-ND 4.0; MMS-TTS is CC BY-NC 4.0. Non-commercial coursework use only.

---

## 3. Repository layout

```
.claude/settings.json      (already present: safety rules)
.overnight/                (runner hand-off files; gitignored)
CLAUDE.md  PROGRESS.md  DECISIONS.md  NEEDS_USER.md (only if needed)  README.md
Makefile  pyproject.toml  config.yaml  docker-compose.yml  .gitignore
data/       raw/  landmarks/  labels.json  split.json  sentence_cache.sqlite   (gitignored except labels.json, split.json)
models/     mediapipe/*.task   champion/model.onnx   (gitignored)
src/signs/  features.py  dataset.py  augment.py  model.py  train.py  export.py  register.py
scripts/    download_data.sh  extract_landmarks.py  make_demo_sequences.py  precompute_sentences.py  simulate.py  pull_champion.py
api/        app/ (main.py, segmenter.py, inference.py, llm.py, sentences.py, tts_client.py, state.py)  Dockerfile  requirements.txt
tts/        app.py  Dockerfile  requirements.txt
web/        index.html  app.js  fingers.js  style.css  vendor/  models/  demo/
tests/      unit and end-to-end tests
logs/       (gitignored)
```

`config.yaml` holds every tunable number (segmentation thresholds, confidence threshold, LLM settings, ports) so nothing is hard-coded twice.

---

## 4. Milestones

Do them in order. Each ends with its "Done when" checks actually run, the results noted in `PROGRESS.md`, and a commit.

### M0 — Bootstrap
- Check tools: `uv`, `git`, `docker`, `docker model`. (Kaggle credentials are not needed, see section 2.) Missing pieces go to `NEEDS_USER.md`.
- Create the layout above, `pyproject.toml` (torch, mediapipe, numpy, pandas, pyarrow, pyyaml, mlflow, onnx, onnxruntime, fastapi, uvicorn[standard], websockets, httpx, pytest, kaggle, tqdm, opencv-python-headless, playwright), `.gitignore`, `Makefile`, `config.yaml`, empty `DECISIONS.md`, `PROGRESS.md`.
- Write `CLAUDE.md` (under 40 lines): the project goal in 2 lines, the session rules from section 0 in short form, the job hand-off protocol, the quality loop from 0.7, the key paths and commands, "read PROGRESS.md first".
- Start MLflow: `docker compose up -d mlflow` (write the `mlflow` service now).
- Pull the LLM candidates with `docker model pull` (as a job if slow).
- Done when: `uv run python -c "import torch, mediapipe; print(torch.backends.mps.is_available())"` prints `True`; `curl -s localhost:5000` answers; `docker model list` shows at least one model.

### M1 — Data
- The dataset should already be in `data/raw/` (check for `data/raw/.extracted`; otherwise download it as a job, see section 2). Inspect the structure: are clips already cut per sign instance, or are there long videos plus annotation files? Handle whichever it is. If only landmark files are provided and no videos, use them, match their hand and pose points to the topology in section 2, and log the decision.
- Write `DATASET_NOTES.md` (structure, clip counts per word and per signer, frame rates, anything odd).
- Write `data/labels.json`: for each class its id, folder name, English word and **Bangla word in Bangla script** (you translate; mark any uncertain ones in `DECISIONS.md`). Write `data/split.json`.
- Done when: the clip, word and signer counts are logged and close to 9,307 / 60 / 18 (record the real numbers).

### M2 — Landmarks
- Download the MediaPipe `.task` files into `models/mediapipe/`.
- `scripts/extract_landmarks.py`: Tasks API in VIDEO mode, one process per CPU core minus one, float16 `.npz` per clip in `data/landmarks/`, a `manifest.parquet`, resumable, failures logged.
- Test on 20 clips, time it, estimate the total, then hand off the full run as a job.
- Done when: at least 98% of clips have landmarks; the hand-detection rate per clip is recorded in the manifest.

### M3 — Train and export
- Implement `features.py`, `augment.py`, `dataset.py`, `model.py`, `train.py` (MLflow logging to `http://localhost:5000`, experiment `bdsl-landmarks`).
- Smoke test: 1 epoch on a small subset in the foreground.
- Job 1: held-out run (train 14 signers, validate 2, test U4 + U8 once at the end).
- Job 2: final model on all 18 signers. Export ONNX, check parity, measure CPU latency, register it and set alias `champion`. `scripts/pull_champion.py` copies the champion ONNX and `labels.json` into `models/champion/`.
- Done when: `models/champion/model.onnx` exists, CPU inference per clip is under 20 ms, the held-out test accuracy is recorded in `PROGRESS.md`.

### M4 — Real-time backend
- `segmenter.py`, per frame: the person is "at rest" when no hand is detected, or every detected wrist is below `rest_line_y` (default 0.80 of the frame height). A sign starts after 3 frames out of rest and ends after 12 frames at rest. Ignore signs shorter than 8 frames; cut at 150. Classify the buffered sign. If confidence is at least 0.45, emit the word; otherwise emit "unclear" (shown as "?", not used for sentences). The sentence ends after 60 frames at rest with at least 1 word.
- `state.py`: a state machine `IDLE → SIGNING → GENERATING → CHOOSING → SPEAKING → IDLE`.
- WebSocket `/ws/stream`. The client sends one message per frame: `{"t": ms, "hands": [[21×3] or null, [21×3] or null], "pose": [33×3] or null}` (coordinates rounded to 4 decimals). The client can also send `{"type": "select", "index": 1-4}`, `{"type": "regenerate"}`, `{"type": "reset"}`, `{"type": "undo"}`. The server sends `state`, `sign_start`, `word` (`word_bn`, `word_en`, `conf`, `latency_ms`), `unclear`, `sentence_options` (4 items with `text` and `audio_url`, plus `source` cache|llm|fallback and `latency_ms`) and `speak` (`text`, `audio_url`).
- REST: `GET /api/health`, `GET /api/labels`, `POST /api/predict` (a frame sequence → top-5), `POST /api/sentences` (words → 4 sentences).
- `scripts/make_demo_sequences.py`: export landmark sequences of about 8 test-signer clips to `web/demo/*.json`.
- `scripts/simulate.py`: stream a scripted session over the WebSocket (clip A, 20 rest frames, clip B, 70 rest frames, then select 1) and assert the event order. Use a stub sentence generator until M5.
- Unit tests for the segmenter, the state machine and the features.
- Done when: `pytest` passes and `simulate.py` against a locally running API shows words, 4 options and a speak event.

### M5 — Local LLM sentences
- `llm.py`: an OpenAI-compatible client for Docker Model Runner. Prompt (system message, in English):
  "You turn Bangla Sign Language word sequences into natural, colloquial Bangladeshi Bangla. The signer used these words, in order: {words}. This vocabulary has almost no verbs, so infer the most likely everyday meanings. Return only JSON: {"sentences": [four strings]}. The 4 sentences must be different, at most 8 words each, written in Bangla script, and cover different intents: 1) a statement or need, 2) a question, 3) a request, 4) another likely meaning. Each sentence must keep the meaning of every given word." Include the বাবা + ভাত example as a few-shot.
- Validate: exactly 4 unique non-empty strings, mostly Bangla script (U+0980–U+09FF). On failure, retry once at a lower temperature, then fall back to simple templates. Never return fewer than 4 options.
- Pick the LLM: run both candidates on 5 word combinations, judge the Bangla yourself, keep the more natural one, log it.
- `sentences.py`: cache lookup first, then the LLM, then store the result. "Regenerate" asks for 4 new options that avoid the previous ones and is not cached.
- Done when: `/api/sentences` returns 4 valid Bangla sentences in under 4 s uncached and under 50 ms cached; the fallback is tested by pointing at a dead endpoint.

### M6 — Local text-to-speech
- `tts/app.py`: `POST /tts {"text"}` → returns `{"audio_url"}`, `GET /tts/audio/<sha1>.wav` serves the file; cache on disk.
- When options are generated, the API asks the TTS service for all 4 in parallel, so audio is ready before the person chooses.
- Done when: 4 sentences synthesise to valid WAV files, each under 1.5 s on CPU (log the times), and `sentence_options` events carry working audio URLs.

### M7 — Frontend
- `web/index.html`, `app.js`, `fingers.js`, `style.css`. Dark, high-contrast, large Bangla text (use a Bangla-capable system font stack).
- Left: mirrored webcam view with the hand and pose skeleton drawn on a canvas. Right: a status line (Signing… / Thinking… / Choose 1–4 / Speaking), the words so far as chips (Bangla large, English small), and 4 numbered option cards.
- MediaPipe tasks-vision in the browser with the GPU delegate, targeting 25+ fps, streaming frames over the WebSocket.
- `fingers.js`, only in the CHOOSING state: count extended fingers on the most visible hand. The same count for 20 consecutive frames confirms it (show a progress ring). 1–4 selects, 5 regenerates, 0 (fist) resets. Keyboard fallback: keys 1–5, Esc, Backspace (undo). Cards are also clickable.
- Play the chosen sentence's audio immediately; show it large.
- A "Demo" button replays the sequences in `web/demo/` through the same pipeline, so the system can be shown without signing.
- Show small latency badges (word, sentences, speech).
- Browser test with Playwright and Chromium using a fake camera fed from a test clip (convert it to `.y4m` with ffmpeg; `imageio-ffmpeg` provides a binary if needed): check that landmarks are detected, at least one `word` event arrives and the Demo flow reaches `speak`. Save a screenshot to `docs/screenshot.png`.
- Done when: the Playwright test passes with no console errors.

### M8 — Docker Compose
- Dockerfiles for `api` (python:3.11-slim, onnxruntime, champion model baked in) and `tts` (python:3.11-slim, CPU torch, MMS model baked in). `web` uses nginx:alpine with the static files and the proxy config. `mlflow` uses the official MLflow image with `./mlflow` mounted. The LLM is declared under `models:` and wired into `api`.
- Healthchecks on every service; `api` waits for `tts` to be healthy.
- `Makefile` targets: `setup data landmarks train export up down test simulate e2e`.
- Done when: `docker compose up -d --build` brings every service to healthy, `simulate.py` and the Playwright test pass against `http://localhost:8080`, and `docker compose down` is clean.

### M9 — Precompute and polish
- Job: `scripts/precompute_sentences.py` fills the cache for all 60 single words and all 3,540 ordered word pairs (2 requests at a time, resumable, a progress line every 100).
- `README.md`: what it does, a Mermaid architecture diagram, requirements, setup, `docker compose up`, how to use it (the gestures), the Demo button, troubleshooting (camera permission, Model Runner not enabled, slow first LLM call), the held-out accuracy in one line, licences, known limitations (60 words, mostly nouns, so the LLM infers verbs; live accuracy is lower for new signers and poor lighting).
- Run every test one last time and `docker compose down`.
- Write `MORNING_REPORT.md` for the owner (under 40 lines): what works, the exact commands to start it, the test results, the held-out accuracy, anything that does not work or was simplified, and the first 3 things to try live.
- `git tag v1.0`, set `STATUS: ALL_DONE`, commit. The runner shuts the Mac down after this, so make sure everything is saved and committed first.
- Done when: all of the above is true.

---

## 5. Quality bar
- The person must never be stuck: every state has a way out (timeout, reset gesture, keyboard).
- No silent failures: if the LLM or TTS is down, show a clear message and use the fallback sentences or show text without audio.
- Keep functions small, typed and commented where the logic is not obvious.
- Prefer working and simple over clever. When in doubt, choose the option that is easiest to demo reliably.
