# Signs to Bangla

**Real-time Bangladeshi Sign Language (BdSL) recognition → Bangla sentences → Bangla speech.**
SICIP Batch 2 Final Capstone Project, Advanced Training on Semiconductor and ICT Technology, BRAC University.
**Author:** Ishrak Hamim Mahi (Trainee ID: 1000127744)

Sign BdSL words in front of your webcam. The app shows each word in Bangla, writes 4 short Bangla sentences from them, and reads aloud the one you pick with your fingers. Everything runs locally and is served with Docker Compose.

![App: signs বাবা + চা → 4 sentence options → spoken](screenshots/app_prediction.png)

| | |
| --- | --- |
| **Task** | Isolated sign-word classification (60 words, BdSLW60), extended into sentence generation and speech |
| **Model** | Transformer encoder on MediaPipe hand and pose landmark sequences (PyTorch → ONNX, 1.3 M params) |
| **Result** | **86.4 % top-1 / 95.1 % top-5** on held-out signers U4 + U8, who were never seen in training |
| **Tracking** | MLflow 3.18: 4 runs, registered model `bdsl-landmarks@champion` |
| **Serving** | Docker Compose: nginx web UI, FastAPI + ONNX Runtime, MMS-TTS Bangla, MLflow, and Gemma 3 4B via Docker Model Runner |
| **Report** | [`final_report.md`](final_report.md) · [PDF](Final_Report_Ishrak_Hamim_Mahi.pdf) |

---

## Contents

- [How it works](#how-it-works)
- [Results](#results)
- [Requirements](#requirements)
- [Quick start (Docker)](#quick-start-docker)
- [Reproduce from a fresh clone](#reproduce-from-a-fresh-clone)
- [MLflow experiment tracking](#mlflow-experiment-tracking)
- [Using the app](#using-the-app)
- [API](#api)
- [Repository structure](#repository-structure)
- [Development and tests](#development-and-tests)
- [Troubleshooting](#troubleshooting)
- [Known limitations](#known-limitations)
- [Licences](#licences)

---

## How it works

```mermaid
flowchart LR
  subgraph Browser["Browser (http://localhost:8080)"]
    CAM[Webcam] --> MP["MediaPipe tasks-vision<br/>Hand + Pose landmarks"]
    MP -->|landmarks per frame| WS((WebSocket))
    MP --> FC["fingers.js<br/>finger-count chooser"]
    UI[Words, 4 options, audio]
  end
  subgraph Compose["docker compose"]
    NG["web: nginx<br/>static page + reverse proxy"]
    API["api: FastAPI<br/>segmenter, state machine,<br/>ONNX classifier"]
    TTS["tts: MMS-TTS ben<br/>WAV cache"]
    ML["mlflow :5050"]
    DB[("data/sentence_cache.sqlite")]
  end
  LLM["Docker Model Runner<br/>gemma3 4B (Mac GPU)"]
  WS --> NG --> API
  API --> DB
  API -->|uncached word sets| LLM
  API -->|pre-synthesise 4 options| TTS
  NG -->|/tts| TTS
  API -->|events: word, options, spoken| UI
```

1. **Landmarks:** MediaPipe Hand and Pose Landmarker run in the browser. Only landmarks, never video, go to the server.
2. **Segmentation:** the API detects when a sign starts and ends (hands above or below a rest line).
3. **Classification:** the segment is normalised into a body frame (281 features × 64 frames) and classified by the ONNX Transformer in about 1 ms.
4. **Sentences:** when you show a **👍 thumbs-up** (held for about 1 s), four Bangla sentences come from an SQLite cache (3,592 of 3,600 single words and word pairs are precomputed) or from the local LLM (`ai/gemma3:4B-Q4_K_M`). Replies are validated, with template fallbacks.
5. **Speech:** you pick a sentence with 1–4 fingers. `facebook/mms-tts-ben` (VITS, CPU) speaks it. All four options are pre-synthesised, so audio starts in about 0.5 s.

## Results

Held-out evaluation on **1,276 clips from signers U4 and U8** (the paper's test signers). Validation used signers U1 and U2.

| Metric | Value |
| --- | ---: |
| Test top-1 accuracy | **86.4 %** |
| Test top-5 accuracy | **95.1 %** |
| Best validation accuracy | 82.2 % (epoch 21, early stop at 41) |
| Classes at 100 % | 30 / 60 |
| ONNX CPU latency per clip (p50) | 0.66 ms |
| ONNX vs PyTorch max abs. difference | 3.3e-6 |

![Training curves](screenshots/training_curves.png)

The weakest classes are W99 Data, W48 Chips and W43 Jujube: food words with similar hand shapes near the mouth. See the [confusion matrix](screenshots/confusion_matrix.png) and section 4 of the [report](final_report.md).

## Requirements

- An **Apple Silicon Mac** with a webcam (developed on 24 GB RAM). Other platforms should work for training and serving, but they are untested.
- **Docker Desktop** with **Docker Model Runner** turned on (Settings > AI). To run the host scripts, also turn on host-side TCP on port 12434.
- To retrain or run tests on the host: [**uv**](https://docs.astral.sh/uv/) and Python 3.11, **Node.js/npm** (to vendor MediaPipe JS), `curl` and `unzip`.
- **Chrome** or **Safari**. The camera needs `localhost` or HTTPS.

## Quick start (Docker)

The Docker images bake in the trained model (`models/champion/`). That folder is not in git, so on a fresh clone you first need to run the steps in [Reproduce from a fresh clone](#reproduce-from-a-fresh-clone). Once `models/champion/` exists:

**One command** (like `npm run dev`):

```bash
make dev
```

It starts Docker Desktop if needed, builds and starts every service, waits until they are healthy, opens http://localhost:8080 and streams the logs. **Ctrl+C stops everything.**

The same steps by hand:

```bash
docker model pull ai/gemma3:4B-Q4_K_M   # once (compose also pulls it on first start)
make up                                  # vendors MediaPipe JS + models, builds demo clips, builds images, docker compose up -d
open http://localhost:8080               # allow the camera, or press ▶ Demo
make down                                # stop everything
```

`make up` is a shortcut for `make web-vendor demo` followed by `docker compose up -d --build`.

| Service | Port | Notes |
| --- | --- | --- |
| `web` (nginx) | **8080** | UI, and proxies `/api`, `/ws`, `/tts` |
| `mlflow` | **5050** | Host port 5000 is taken by macOS AirPlay |
| `api` (FastAPI) | internal 8000 | ONNX model baked into the image |
| `tts` (MMS-TTS) | internal 8001 | Weights baked into the image, runs offline |

Services start in order of health (tts → api → web). Check them with `docker compose ps`.

## Reproduce from a fresh clone

Each step is one `make` target. The commands behind every target are in the [`Makefile`](Makefile).

```bash
# 1. Install dependencies (Python 3.11 venv via uv + Playwright browser)
make setup                 # or: python3.11 -m venv .venv && pip install -r requirements.txt && pip install -e .

# 2. Fetch the dataset into data/ and extract landmarks
make data                  # downloads BdSLW60 from Kaggle -> data/raw/, builds clips.parquet, labels.json, split.json
make landmarks             # downloads MediaPipe .task models, extracts landmarks for 9,307 clips (~15 min on 14 cores)

# 3. Train (logs to MLflow)
docker compose up -d mlflow   # MLflow UI on http://localhost:5050
make train                    # held-out run (train 14 signers, val U1+U2, test U4+U8), then final run on all 18 signers

# 4. Review MLflow runs at http://localhost:5050 (experiment "bdsl-landmarks")

# 5. Evaluate, export and register
make export                # ONNX export + parity/latency check, register bdsl-landmarks@champion, copy to models/champion/
make test                  # 57 pytest tests

# 6. Run the Dockerized prediction app
make up && open http://localhost:8080
```

Notes:

- Each training run takes 2–3 minutes on an M-series GPU (MPS). Training can resume from `models/train/*_last.pt`.
- Every hyperparameter is in [`config.yaml`](config.yaml) and is logged to MLflow. The seed is 42, and the signer split is deterministic and saved to `data/split.json`.
- Optional: `uv run python scripts/precompute_sentences.py` fills the sentence cache for all single words and word pairs (about 45 min). Without it, sentences are generated live (about 1 s each).

## MLflow experiment tracking

The MLflow run history is committed in [`mlflow/`](mlflow/): `mlflow.db` plus `artifacts/`. This project's equivalent of `mlruns/`. It uses a tracking server with an SQLite backend instead of the default file store. To browse it:

```bash
docker compose up -d mlflow && open http://localhost:5050
```

| Run | Purpose | Test acc | Test top-5 |
| --- | --- | ---: | ---: |
| `heldout_smoke` (×2) | Pipeline smoke tests (subset, 2–3 epochs) | 12.4 % / 71.7 % | 27.0 % / 91.4 % |
| `heldout` | Signer-independent training and evaluation (reported result) | **86.4 %** | **95.1 %** |
| `final` | Retrained on all 18 signers for 24 epochs; deployed as `bdsl-landmarks` v2 `@champion` | n/a | n/a |

Each run logs 23 parameters, per-epoch `train_loss`, `train_acc`, `lr`, `val_acc` and `val_top5`, and test metrics. Artifacts include the confusion matrix (PNG and CSV), per-class accuracy, `config.yaml`, `split.json` and the ONNX model. Logged model weights are not committed (dataset licence).

![MLflow runs](screenshots/mlflow_runs.png)

## Using the app

1. **Sign a word**, then lower your hands. The Bangla word appears in under 300 ms. You can sign more words.
2. **Take your time between words.** Nothing happens until you say you are done, so you can pause as long as you like before the next sign.
3. **Show a 👍 thumbs-up when you have signed everything.** Hold it for about 1 second, until the ring fills (either hand, thumb pointing up, other fingers curled). Four sentence options appear, numbered 1 to 4. `Enter` does the same.
4. **Choose with your fingers.** Hold up 1, 2, 3 or 4 fingers steadily. A ring fills over about 20 frames, then the sentence is shown large and spoken.
   - **Open palm (5 fingers):** 4 new options.
   - **Fist (0):** start over.
5. Keyboard and mouse also work: press `1`–`4` to choose, `5` for new options, `Enter` instead of the thumbs-up, `Esc` to reset, `Backspace` to remove the last word, or click a card.

**▶ Demo** replays a recorded landmark sequence (বাবা + চা) through the real pipeline, then picks option 1 and speaks it. It works without a camera.

Every state has a timeout, so the app never stays stuck. If no choice is made within 60 s, it goes back to idle. A stuck generation switches to fallback sentences after 8 s.

## API

All routes are reachable through nginx on `http://localhost:8080`.

| Method | Route | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/labels` | The 60 words (id, Bangla, English) |
| `POST` | `/api/predict` | `{"frames": [...landmark frames...], "aspect": 1.78}` → top-5 words with probabilities |
| `POST` | `/api/sentences` | `{"words": ["বাবা", "চা"]}` → 4 Bangla sentence options |
| `WS` | `/ws/stream` | Real-time landmark stream → `word`, `sentence_options`, `speak` events |
| `GET` | `/tts/speak?text=...` | Bangla speech (WAV) |

## Repository structure

```
.
├── README.md              # this file
├── final_report.md        # capstone report (PDF: Final_Report_Ishrak_Hamim_Mahi.pdf)
├── requirements.txt       # pinned deps (exported from uv.lock; pyproject.toml + uv.lock are the source of truth)
├── pyproject.toml, uv.lock
├── config.yaml            # ALL configuration: paths, features, model, training, MLflow, segmenter, LLM, TTS, ports
├── Makefile               # setup / data / landmarks / train / export / up / down / test / simulate / e2e
├── docker-compose.yml     # web + api + tts + mlflow (+ Docker Model Runner LLM)
├── .gitignore, .dockerignore
├── src/signs/             # ML package: features, augment, dataset, model, train, export, register
├── api/                   # FastAPI prediction backend (Dockerfile, app/: main, segmenter, state, inference, llm, sentences)
├── web/                   # browser UI (index.html, app.js, fingers.js, style.css, nginx template, Dockerfile)
├── tts/                   # Bangla TTS microservice (Dockerfile, app.py)
├── scripts/               # download/prepare data, extract landmarks, demo clips, precompute sentences, simulate
├── tests/                 # pytest suite + Playwright browser e2e
├── screenshots/           # report figures (MLflow, app, Docker, training curves, confusion matrix)
├── mlflow/                # MLflow run history (committed; equivalent of mlruns/)
├── models/                # generated locally: champion ONNX, MediaPipe .task, TTS weights (not committed)
└── data/                  # generated locally by `make data` / `make landmarks` (not committed)
```

Supporting notes: [`DATASET_NOTES.md`](DATASET_NOTES.md) (dataset structure and counts) and [`DECISIONS.md`](DECISIONS.md) (design decisions with reasons).

### What is not committed

Raw and derived data (`data/`), trained weights (`models/`, `*.onnx`, `*.pt`, MLflow logged models), the virtual environment, caches, logs, vendored MediaPipe files and the TTS audio cache. The BdSLW60 licence (CC BY-NC-ND) forbids redistributing the dataset or derived data, so everything has to be regenerated with the scripts above.

## Development and tests

```bash
make api          # FastAPI on :8000 (host)
make tts-model    # once: download MMS-TTS weights to models/tts/
make tts          # TTS on :8001 (host)
make web-dev      # nginx container on :8080 proxying to the host api/tts

make test         # pytest: features, data, model pipeline, segmenter, state machine, sentences, TTS, API, compose
make simulate     # replays landmark clips through the WebSocket of the compose stack, end to end to speech
make e2e          # Playwright: fake camera → word, Demo → speak, no console errors
```

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| "Camera unavailable" banner | Allow camera access for the site (browser address bar), and on macOS under System Settings > Privacy & Security > Camera for the browser. Reload. The Demo button still works. |
| Options are generic, or a "LLM unavailable" message appears | Docker Model Runner is off. Turn it on in Docker Desktop > Settings > AI and check with `docker model list`. Then run `docker compose up -d` again. Until then the app uses template fallback sentences. |
| The first sentence request is slow (~10 s) | The model loads into memory on the first call (the API warms it at startup). Later requests take about 1 s uncached and are instant from the cache. |
| Text shown but no audio | The TTS container is down or still starting (`docker compose ps`, `docker compose logs tts`). The app keeps working in text-only mode. Click the page once if the browser blocks autoplay. |
| Words are wrong or missing | Use bright, even light and a plain background. Keep both hands and your shoulders in frame, sign at a normal pace and lower your hands fully between words. |
| `docker compose up` fails building `web` | Run `make web-vendor demo` first (needs `models/mediapipe/` and the dataset), or just use `make up`. |
| MLflow port conflict | MLflow is on 5050 because macOS AirPlay uses port 5000. |

## Known limitations

- Only 60 words, mostly nouns. The LLM has to infer verbs and tense, so some options miss what you meant. That is why there are 4 options to choose from.
- Isolated signs only: lower your hands between words. Continuous signing is not supported.
- Live accuracy for new signers, poor lighting, cluttered backgrounds and signs partly out of frame is lower than the held-out figure.
- Three or more words, or one of the 8 uncached pairs, need a live LLM call (about 1 s).
- The 4B LLM sometimes returns non-Bangla script. Those replies are rejected and replaced by fallback sentences.
- The finger counter uses the most visible hand and expects your palm to face the camera.

## Licences

- **BdSLW60** dataset: CC BY-NC-ND 4.0. The dataset, landmarks and trained weights are not redistributed in this repo.
- **MMS-TTS** (`facebook/mms-tts-ben`): CC BY-NC 4.0.
- **MediaPipe** (Apache 2.0) and **Gemma 3** (Gemma Terms of Use).
- This project is **non-commercial coursework only**.
