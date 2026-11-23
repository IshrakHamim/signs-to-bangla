# Signs to Bangla

Sign Bangladeshi Sign Language (BdSL) words in front of your webcam. The app shows each word in Bangla, writes 4 short Bangla sentences from them, and reads aloud the one you pick with your fingers. Everything runs locally on the Mac.

- Vocabulary: the 60 words of the BdSLW60 dataset.
- Word recognition: MediaPipe hand and pose landmarks fed to a small Transformer (ONNX on CPU).
- Sentences: a local LLM through Docker Model Runner (`ai/gemma3:4B-Q4_K_M`), with an SQLite cache that already holds all single words and word pairs.
- Speech: `facebook/mms-tts-ben` (VITS), running on CPU in its own container.

**Held-out accuracy** (test signers U4 and U8, never seen in training): **86.4 % top-1, 95.1 % top-5**.

## Architecture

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

## Requirements

- An Apple Silicon Mac with a webcam. We used 24 GB RAM.
- Docker Desktop with **Docker Model Runner** turned on (Settings > AI). Turn on host-side TCP on port 12434 too if you want to run the host scripts.
- To rebuild, retrain or run tests on the host: `uv` and Python 3.11, plus the BdSLW60 dataset in `data/raw/`.
- Chrome or Safari. The camera needs `localhost` or HTTPS.

## Setup and start

```bash
docker model pull ai/gemma3:4B-Q4_K_M   # once (compose also pulls it on first start)
make up                                  # vendors MediaPipe JS/models, builds the demo clip, builds images, docker compose up -d
# or, if web/vendor, web/models and web/demo already exist:
docker compose up -d --build
open http://localhost:8080
make down                                # stop everything
```

The images include the trained model (`models/champion/model.onnx`) and the MMS-TTS weights. The `api` and `tts` services stay on the internal Docker network, and nginx proxies `/api`, `/ws` and `/tts` on port 8080. MLflow runs at http://localhost:5050. Host port 5000 is taken by macOS AirPlay.

Developer loop (no compose): `make api` (:8000), `make tts` (:8001), `make web-dev` (:8080 → host api/tts).
Tests: `make test` (pytest), `make simulate` (replays landmark clips through the WebSocket into speech), `make e2e` (Playwright with a fake camera).

## How to use it

1. **Sign a word**, then lower your hands. The Bangla word appears in under 300 ms. You can sign more words.
2. **Rest your hands for about 2 seconds.** Four sentence options appear, numbered 1 to 4.
3. **Choose with your fingers.** Hold up 1, 2, 3 or 4 fingers steadily. A ring fills over about 20 frames, then the sentence is shown large and spoken.
   - **Open palm (5 fingers)**: 4 new options.
   - **Fist (0)**: start over.
4. Keyboard and mouse also work. Press `1`–`4` to choose, `5` for new options, `Esc` to reset, `Backspace` to remove the last word. You can also click a card.

Every state has a timeout, so the app never stays stuck. If a choice takes longer than 60 s, it goes back to idle. A stuck generation switches to fallback sentences after 8 s.

**Demo button**: plays a recorded landmark sequence (বাবা + চা) through the real pipeline, then picks option 1 and speaks it. It works without a camera.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| "Camera unavailable" banner | Allow camera access for the site (browser address bar), and on macOS under System Settings > Privacy & Security > Camera for the browser. Reload. The Demo button still works. |
| Options are generic, or a "LLM unavailable" message appears | Docker Model Runner is off. Turn it on in Docker Desktop > Settings > AI and check with `docker model list`. Then `docker compose up -d` again. Until then the app uses template fallback sentences. |
| The first sentence request is slow (~10 s) | The model loads into memory on the first call (the API warms it at startup). Later requests take about 1 s uncached and are instant from the cache. |
| Text shown but no audio | The TTS container is down or still starting (`docker compose ps`, `docker compose logs tts`). The app keeps working in text-only mode. |
| Words are wrong or missing | Use bright, even light and a plain background. Keep both hands and your shoulders in frame, sign at a normal pace and lower your hands fully between words. |

## Licences

- **BdSLW60** dataset: CC BY-NC-ND 4.0. The dataset, landmarks and trained weights are not redistributed in this repo.
- **MMS-TTS** (`facebook/mms-tts-ben`): CC BY-NC 4.0.
- MediaPipe (Apache 2.0) and Gemma 3 (Gemma Terms of Use).
- This project is **non-commercial coursework only**.

## Known limitations

- Only 60 words, mostly nouns. The LLM has to infer verbs and tense, so some options miss what you meant. That is why there are 4 options to choose from.
- Live accuracy is lower than the held-out figure for new signers, poor lighting, cluttered backgrounds and signs only partly in frame.
- Sentences are precomputed for single words and ordered pairs (3,592 of 3,600 cached). Three or more words, or the last few uncached pairs, need a live LLM call, about 1 s.
- The 4B LLM sometimes returns non-Bangla script. Those replies are rejected and replaced by fallback sentences.
- The finger counter uses the most visible hand and expects your palm to face the camera.
