<div align="center">

<img src="docs/cover_logos.png" alt="Government of Bangladesh, ADB, BRAC University and SICIP logos" width="100%">

# Advanced Training on Semiconductor and ICT Technology, BRAC University

---

## Final Capstone Project

Project Title: Signs to Bangla — Real-Time Bangladeshi Sign Language Recognition with Bangla Sentence Generation and Speech

---

Submitted by<br>
**Ishrak Hamim Mahi**<br>
Trainee ID: 1000127744

Submission date<br>
29 November 2026

SICIP Batch 2

</div>

---

## Table of Contents

1. [Introduction](#1-introduction)
   - [1.1 Brief Introduction](#11-brief-introduction)
   - [1.2 Problem Statement](#12-problem-statement)
   - [1.3 Objectives](#13-objectives)
2. [Dataset and Preparation](#2-dataset-and-preparation)
   - [2.1 Dataset Description](#21-dataset-description)
   - [2.2 Data Access](#22-data-access)
   - [2.3 Preprocessing](#23-preprocessing)
3. [Methodology](#3-methodology)
   - [3.1 Course Techniques Used](#31-course-techniques-used)
   - [3.2 Model Architecture](#32-model-architecture)
   - [3.3 Training Strategy](#33-training-strategy)
4. [Experiments and Results](#4-experiments-and-results)
   - [4.1 MLflow Tracking](#41-mlflow-tracking)
   - [4.2 Evaluation Results](#42-evaluation-results)
5. [Prediction App and Docker](#5-prediction-app-and-docker)
   - [5.1 Prediction Pipeline](#51-prediction-pipeline)
   - [5.2 Prediction UI](#52-prediction-ui)
   - [5.3 Docker Serving](#53-docker-serving)
6. [Repository and Reproducibility](#6-repository-and-reproducibility)
   - [6.1 Repository Structure](#61-repository-structure)
   - [6.2 GitHub Rules](#62-github-rules)
   - [6.3 Reproducibility](#63-reproducibility)
7. [Limitations and Future Work](#7-limitations-and-future-work)
   - [7.1 Limitations](#71-limitations)
   - [7.2 Future Improvements](#72-future-improvements)
8. [Conclusion](#8-conclusion)
- [Appendix](#appendix)
   - [A. Final Submission Checklist](#a-final-submission-checklist)
   - [B. Final Notes](#b-final-notes)

---

## 1. Introduction

### 1.1 Brief Introduction

This project works in **assistive technology / computer vision**. It is a real-time system that recognises **Bangladeshi Sign Language (BdSL)** words from a webcam. It turns them into short, natural **Bangla sentences** and **speaks** the chosen sentence aloud.

The core ML component is a **Transformer encoder** trained on **MediaPipe hand and body landmark sequences** from the BdSLW60 dataset, which covers 60 BdSL words. Around it, the final system adds:

- a **signing segmenter** and session state machine served by a FastAPI WebSocket backend,
- a **local large language model** (Gemma 3 4B through Docker Model Runner) that writes four candidate Bangla sentences from the recognised words,
- a **Bangla text-to-speech** model (Meta MMS-TTS, VITS) that reads out the sentence the user picks with a finger-count gesture.

The whole system runs locally and is served with **Docker Compose**. A browser at `http://localhost:8080` is all the user needs.

### 1.2 Problem Statement

Most hearing people in Bangladesh do not understand BdSL, and there are few certified interpreters. Deaf and hard-of-hearing people therefore struggle to communicate in everyday places such as shops, clinics and offices.

- **Input:** a live webcam stream of a person signing BdSL words. The browser turns each frame into 2D/3D hand and pose landmarks. A REST endpoint also accepts a recorded landmark sequence.
- **Output:** the recognised Bangla word(s) with confidence. The system then gives four grammatical Bangla sentences built from those words, and spoken Bangla audio of the sentence the signer selects.
- **Users:** BdSL signers who want to be understood by non-signers, and the people they talk to. It is also useful for teaching BdSL vocabulary.
- **Why it matters:** an isolated-word classifier alone gives "Father … Tea", which is not how people speak. Adding sentence generation and speech turns recognised signs into natural spoken Bangla. Running everything locally keeps the camera feed private and works without internet access.

### 1.3 Objectives

1. **Train** a signer-independent sign-word classifier on BdSLW60 landmark sequences, and evaluate it on signers never seen during training.
2. **Track** every training and evaluation run with **MLflow**: parameters, per-epoch metrics, confusion matrices and model artifacts. Register the selected model under a `champion` alias.
3. **Build a real-time prediction UI** that takes live webcam signing (plus a recorded Demo) and shows words, sentence options and spoken output.
4. **Serve** the whole system with **Docker Compose**: web, API, TTS and MLflow containers, with a local LLM from Docker Model Runner.
5. Make the work **reproducible** from a fresh clone: scripted data download, a single config file, fixed seeds, Makefile targets and an automated test suite.

---

## 2. Dataset and Preparation

### 2.1 Dataset Description

| Property | Value |
| --- | --- |
| Name | **BdSLW60**, a word-level Bangladeshi Sign Language video dataset |
| Source | Kaggle (`hasaniut/bdslw60`), from the BdSLW60 paper. Licence: CC BY-NC-ND 4.0 |
| Raw data | 777 long RGB videos (773 annotated), 15–30 fps, 640×480 to 1920×1080 |
| Samples | **9,307 sign clips**. Each clip is an annotated frame range inside a long video, and the total matches the paper exactly |
| Classes | **60 words** (e.g. বাবা Father, চা Tea, ডাক্তার Doctor, আম Mango) |
| Signers | 18 (U1–U18). 13 cover all 60 words, U10 covers 28 and 5 cover only 9–10 |
| Input type | Video, converted to **time-series of landmarks** (hands 2×21×3, pose 9×3 per frame) |
| Target | Word class label (0–59), mapped to a Bangla word and an English gloss in `data/labels.json` |

Clip lengths range from 5 to 163 frames (median 31). There are between 113 and 219 clips per word, so the classes are moderately imbalanced. Full notes are in `DATASET_NOTES.md`.

### 2.2 Data Access

The dataset is **not committed** to GitHub. `scripts/download_data.sh` (run with `make data`) downloads the archive anonymously from the Kaggle API into `data/raw/`. The download is resumable, and the script unzips the archive and writes a `.extracted` marker so it never downloads twice.

`scripts/prepare_data.py` then parses the per-folder annotation files (`output1.json`) into a clip index, `data/clips.parquet`, with one row per clip: word, label, signer, video and start/end frame. The same script writes `data/labels.json` and `data/split.json`.

Everything under `data/raw/`, `data/landmarks/`, the parquet files and the SQLite caches is listed in `.gitignore`.

### 2.3 Preprocessing

1. **Landmark extraction** (`scripts/extract_landmarks.py`, `make landmarks`). MediaPipe Tasks Hand Landmarker and Pose Landmarker (float16) run in video mode on every clip's frame range, on 14 parallel workers in about 15 minutes. All 9,307 clips were processed, with a mean hand-detection rate of 0.87. Hands go into image-left/right slots by wrist position, not by MediaPipe's handedness label, which flips with mirroring.
2. **Normalisation** (`src/signs/features.py`). x is scaled by the frame aspect ratio. Coordinates are then moved into a **body frame**: the shoulder midpoint becomes the origin and the shoulder width the unit. Centre and scale are medians over the clip. This makes features consistent across 16:9 and 4:3 video and the webcam.
3. **Feature vector of 281 values per frame**: body-frame hands (126), pose (27), hand-local coordinates relative to each wrist (126) and 2 hand-presence flags. Missing hands are gap-filled from neighbouring frames.
4. **Temporal resampling** of every clip to a fixed **64 frames**.
5. **Train / validation / test split by signer**, so the model is tested on people it has never seen:
   - Test: **U4, U8**, the same signers as the paper (1,276 clips).
   - Validation: **U1, U2**, chosen with a seeded random sample of full-coverage signers (1,719 clips).
   - Train: the other 14 signers (6,312 clips).
6. **Data augmentation**, training only (`src/signs/augment.py`): horizontal mirroring with hand/pose swap, random rotation (±15°), scale (0.9–1.1) and shift, a non-uniform time warp (speed 0.8–1.25×) with end-trim and frame drop, and blanking one hand for a short span to simulate tracking dropouts.

---

## 3. Methodology

### 3.1 Course Techniques Used

| Technique | Where used |
| --- | --- |
| MLflow experiment tracking (params, per-epoch metrics, artifacts) | `src/signs/train.py`, MLflow server in `docker-compose.yml` |
| MLflow Model Registry (`bdsl-landmarks@champion`) | `src/signs/register.py`, `scripts/pull_champion.py` |
| Dockerized prediction app (multi-service Compose) | `docker-compose.yml`, `api/Dockerfile`, `tts/Dockerfile`, `web/Dockerfile` |
| Transformer (deep-learning sequence classifier) | `src/signs/model.py` |
| Feature engineering with a pretrained vision model (MediaPipe landmarks) | `scripts/extract_landmarks.py`, `src/signs/features.py` |
| Data augmentation | `src/signs/augment.py`, `src/signs/dataset.py` |
| Signer-independent validation and early stopping | `scripts/prepare_data.py`, `src/signs/train.py` |
| Model export and optimisation for CPU inference (ONNX) | `src/signs/export.py`, `api/app/inference.py` |
| API model serving (FastAPI REST and WebSocket) | `api/app/main.py`, `api/app/segmenter.py`, `api/app/state.py` |
| Web UI for live prediction | `web/index.html`, `web/app.js`, `web/fingers.js` |
| Evaluation and error analysis (top-k, confusion matrix, per-class accuracy) | `src/signs/train.py` (`evaluate`, `log_confusion`) |
| Generative AI: LLM sentence generation with validation and caching | `api/app/llm.py`, `api/app/sentences.py`, `scripts/precompute_sentences.py` |
| Pretrained speech model (text-to-speech) | `tts/app.py` |
| Automated testing (unit, API, browser end-to-end) | `tests/` |

### 3.2 Model Architecture

**SignTransformer** (`src/signs/model.py`) is a Transformer encoder trained from scratch on the landmark sequences:

- **Input:** a (64 × 281) feature sequence.
- **Embedding:** Linear(281 → 192) + LayerNorm, a learnable **[CLS] token** and **learned positional embeddings** (65 positions).
- **Encoder:** 4 pre-norm Transformer encoder layers, model width 192, 4 attention heads, feed-forward width 384, GELU, dropout 0.2.
- **Head:** LayerNorm on the [CLS] output, then Linear(192 → 60) logits.
- **Loss:** cross-entropy with **label smoothing 0.1**.
- **Optimiser:** **AdamW** (lr 1e-3, weight decay 0.05), gradient clipping at 1.0.
- **Schedule:** 5-epoch linear warm-up, then cosine decay to 0, stepped per batch.
- **Pretrained weights:** none for the classifier itself. The pretrained models in the pipeline are **MediaPipe Hand/Pose Landmarker** (feature extraction), **Gemma 3 4B Q4_K_M** (sentence generation) and **facebook/mms-tts-ben** (speech). All three are used without fine-tuning.

For serving, the PyTorch model is exported to **ONNX (opset 17)** and runs on ONNX Runtime CPU. The largest difference from PyTorch was 3.3 × 10⁻⁶, the top-1 prediction agreed 100 % of the time, and median latency is **0.66 ms** (p95 0.78 ms).

### 3.3 Training Strategy

All hyperparameters live in `config.yaml`. Training runs on Apple Silicon (PyTorch MPS) with batch size 64, seed 42 and a seeded per-epoch shuffle. The script is resumable from checkpoints.

Training has two stages (`make train`):

1. **Held-out run** (`--mode heldout`). The model trains on the 14 training signers and is validated on U1+U2 after every epoch, for at most 120 epochs. Training stops early after **20 epochs without improvement**. The checkpoint with the **highest validation accuracy** is kept. That was epoch 21, and the run stopped at epoch 41. This checkpoint is scored **once** on the unseen test signers U4+U8, which gives the reported generalisation numbers.
2. **Final run** (`--mode final`). The same architecture is retrained on **all 18 signers** for ⌈21 × 1.1⌉ = **24 epochs**. The epoch count comes from the held-out run, because there is no validation set left. This model gets the most data. It is exported to ONNX, registered in MLflow and deployed.

Before the full runs, two short **smoke runs** checked the pipeline end to end on small subsets and few epochs.

---

## 4. Experiments and Results

### 4.1 MLflow Tracking

All runs are logged to the experiment **`bdsl-landmarks`** on an MLflow 3.18 server. The server runs in Docker on port 5050, with an SQLite backend and served artifacts. The run history is committed in `mlflow/`: `mlflow.db` plus `mlflow/artifacts/`. A reviewer can browse it by running `docker compose up -d mlflow`.

> **Note:** this project keeps the MLflow store in `mlflow/` instead of the default `mlruns/` folder, because it uses an MLflow tracking server. The folder is **not ignored** and plays the role of `mlruns/`. Only the logged ONNX weights are excluded, because they were trained on CC BY-NC-ND data.

- **Parameters logged (23 per run):** mode, epochs, subset limit, train/val clip counts, device, sequence length, every `model.*` hyperparameter (d_model, layers, heads, ff, dropout, num_classes) and every `train.*` hyperparameter (lr, weight decay, warm-up, label smoothing, batch size, max epochs, patience, seed, test signers, final-epoch factor).
- **Metrics logged:** per epoch `train_loss`, `train_acc`, `lr`, `val_acc` and `val_top5`. Per run `best_epoch`, `test_acc` and `test_top5`. For the final run also `heldout_test_acc`, `onnx_parity_max_abs_diff` and `onnx_latency_ms_p50`.
- **Artifacts saved:** `config.yaml`, `split.json`, the run summary JSON, the test **confusion matrix** (PNG and CSV), **per-class accuracy** JSON, `labels.json`, `export.json` and the logged ONNX model. The model is registered as **`bdsl-landmarks` v2, alias `champion`**.
- **Number of runs: 4**

| Run | Data | Epochs | Val acc | Test acc (U4+U8) | Test top-5 |
| --- | --- | --- | --- | --- | --- |
| heldout_smoke #1 | 512 train / 128 val clips | 2 | 0.078 | 0.124 | 0.270 |
| heldout_smoke #2 | full train / val | 3 | 0.689 | 0.717 | 0.914 |
| **heldout** | 6,312 train / 1,719 val | 41 (best 21) | **0.822** (best) | **0.864** | **0.951** |
| **final** (deployed) | all 9,307 clips | 24 | n/a | n/a (no held-out data) | n/a |

- **Best run:** `heldout` gives the reported accuracy, because it is the only full run with a clean, signer-independent test. Its best checkpoint was chosen by validation accuracy and never by test accuracy. The **`final`** run is the **deployed champion**. It uses the configuration and epoch budget the held-out run validated, retrained on all signers so the live app has as much signer variety as possible.

![MLflow runs in experiment bdsl-landmarks](screenshots/mlflow_runs.png)

*Figure 1: The four MLflow runs in the `bdsl-landmarks` experiment.*

![MLflow held-out run metrics](screenshots/mlflow_heldout_run.png)

*Figure 2: Metrics of the held-out run in MLflow (test accuracy 0.864, test top-5 0.951).*

![MLflow model registry](screenshots/mlflow_model_registry.png)

*Figure 3: The registered model `bdsl-landmarks`. Version 2 is tagged `@champion` and is the version baked into the API image.*

### 4.2 Evaluation Results

Test set: **1,276 clips from signers U4 and U8, neither seen in training or validation.**

| Metric | Value |
| --- | ---: |
| Test top-1 accuracy (U4+U8) | **86.4 %** |
| Test top-5 accuracy (U4+U8) | **95.1 %** |
| Best validation accuracy (U1+U2) | 82.2 % |
| Classes at 100 % test accuracy | 30 / 60 |
| ONNX vs PyTorch max abs. difference | 3.3 × 10⁻⁶ |
| ONNX CPU latency per clip (p50 / p95) | 0.66 ms / 0.78 ms |
| Server-side word latency in the live app | ~1–7 ms after the hands drop |
| Sentence options (cache hit / live LLM) | < 3 ms / ~1 s |
| Speech start after choice | ~0.5 s |
| Automated tests | 57 passed (plus Playwright browser end-to-end) |

**Interpretation:**

- The model recognises **86 % of signs from completely new signers** on the first guess, and the right word is in the top five **95 %** of the time. Variation between signers is the main difficulty in sign recognition, so this is a strong result for a compact model (about 1.3 M parameters) that uses only landmarks.
- Training accuracy reaches about 98 % while validation plateaus around 80–82 % (Figure 4). Some overfitting remains despite augmentation, label smoothing and dropout. Early stopping keeps the best checkpoint.
- **Errors are concentrated in a few words** (Figure 5). Half of the 60 classes are perfect, and the weakest are **W99 "Data" (10 %)**, **W48 "Chips" (23 %)** and **W43 "Jujube" (27 %)**, followed by "Grapes", "Grandmother" and "Sugar". These are mostly food words that share similar hand shapes near the mouth, so they need finer finger detail than landmarks capture well. The four sentence options and the top-5 output help absorb some of these mistakes in the app.

![Training curves](screenshots/training_curves.png)

*Figure 4: Training loss (held-out and final runs) and accuracy for the held-out run. Data comes from the MLflow metric history.*

![Confusion matrix](screenshots/confusion_matrix.png)

*Figure 5: Row-normalised confusion matrix on the unseen test signers U4+U8. This is the MLflow artifact `heldout_test_confusion.png`.*

---

## 5. Prediction App and Docker

### 5.1 Prediction Pipeline

1. **Input:** the user signs one or more BdSL words in front of the webcam. A **Demo** button replays recorded landmark sequences (বাবা + চা) through the same pipeline, so the app can be checked without a camera. For programmatic use, `POST /api/predict` accepts a landmark sequence and returns the top-5 words.
2. **In the browser:** MediaPipe Tasks Vision (WASM/WebGL, the same model files as training) extracts hand and pose landmarks from every frame. Only landmarks, never video, are streamed over a WebSocket to the API.
3. **Segmentation:** the API's segmenter detects when a sign starts (hands rise above a rest line) and ends (hands rest for 12 frames). The API then applies **the same feature pipeline as training**: body-frame normalisation, 281 features and resampling to 64 frames.
4. **Classification:** the ONNX Transformer returns the word and its confidence. Predictions below a confidence threshold of 0.45 are ignored.
5. **Sentence generation:** the signer shows a **thumbs-up** (held for about 1 s, with a filling ring as feedback) when all words are signed, or presses Enter. Only then do the recognised words go to the sentence service, and the thumbs-up itself is discarded rather than classified as a word. The first version started generating after a fixed rest of about 2 s. In live testing that was confusing: it often fired before the signer had started the next word, and it was unclear when it would fire. An explicit "done" gesture puts the signer in control. The automatic timer is still available in `config.yaml` (`segmenter.sentence_end_ms`) but is off by default. It returns four Bangla sentences, either from an SQLite cache (3,592 of 3,600 single words and ordered word pairs are precomputed) or from a live call to the **Gemma 3 4B** LLM. Replies are validated: JSON format, at most 12 words, and at least 70 % Bangla script. If the LLM fails, template sentences are used instead.
6. **Choice and speech:** the signer holds up **1–4 fingers** to pick a sentence (open palm = new options, fist = reset). The app then plays audio from the **MMS-TTS Bangla** service, which pre-synthesises all four options so playback starts quickly.
7. **Output displayed:** recognised Bangla words with English glosses, four numbered sentence options, the chosen sentence in large text, and live latency badges.

### 5.2 Prediction UI

The UI is a static HTML/CSS/JavaScript single-page app (`web/`) served by **nginx**, with a **FastAPI** backend (REST and WebSocket) and a FastAPI TTS microservice. Plain JavaScript is used instead of Streamlit or Gradio because the app has to run MediaPipe on webcam frames in real time inside the browser.

The left panel shows the camera feed with a landmark overlay and a rest-line guide. The right panel shows the session state, the recognised words, the four sentence options and the spoken sentence. Keyboard (`1`–`4`, `5`, `Enter`, `Esc`, `Backspace`) and mouse controls work alongside the gestures: thumbs-up to finish signing, 1–4 fingers to choose, open palm for new options and fist to reset.

![Prediction UI – live webcam](screenshots/app_live.png)

*Figure 6: The app tracking a live signer on the laptop webcam, with the landmark overlay and the rest-line guide.*

![Prediction UI – sentence options](screenshots/app_options.png)

*Figure 7: After the Demo signs বাবা (Father) and চা (Tea), four Bangla sentence options appear.*

![Prediction UI – spoken output](screenshots/app_prediction.png)

*Figure 8: Option 1, "বাবা চা খাবে।" ("Father will have tea."), is selected and spoken. Badges show word 5 ms, sentences 1 ms (cache) and speech start 572 ms.*

### 5.3 Docker Serving

The repository contains a `docker-compose.yml` and three Dockerfiles:

- **web:** nginx serving the UI and reverse-proxying `/api`, `/ws` and `/tts`. This is the only app port (8080).
- **api:** FastAPI + ONNX Runtime, with the champion model baked into the image.
- **tts:** MMS-TTS Bangla, with model weights baked in at build time. It runs offline.
- **mlflow:** the tracking server, on port 5050.

The LLM comes from **Docker Model Runner** through the Compose `models:` element. Services start in order of health (tts → api → web), and the sentence cache is persisted through a bind mount. The **README** explains how to build and run the stack, with `make dev` as the one-command start (it starts Docker if needed, waits until every service is healthy, opens the browser and stops everything on Ctrl+C), plus `make up` and `make down`.

The screenshots in Figures 6–8 were taken from the **Docker-served** app at `http://localhost:8080`. Figure 9 shows all four containers healthy.

![Docker compose services healthy](screenshots/docker_compose_ps.png)

*Figure 9: `docker compose ps`. The web, api, tts and mlflow containers are healthy, and the API health check through nginx succeeds.*

---

## 6. Repository and Reproducibility

### 6.1 Repository Structure

| Path | Contents |
| --- | --- |
| `README.md` | Overview, setup, usage, reproduction steps, troubleshooting |
| `final_report.md` | This report |
| `requirements.txt` | Pinned Python dependencies, exported from `uv.lock`. `pyproject.toml` and `uv.lock` are the source of truth |
| `.gitignore`, `.dockerignore` | Exclude data, caches, weights and the venv. `mlflow/` run history is kept |
| `docker-compose.yml` + `api/Dockerfile`, `tts/Dockerfile`, `web/Dockerfile` | Docker serving |
| `Makefile` | One-line targets for every step (`setup`, `data`, `landmarks`, `train`, `export`, `up`, `test`, …) |
| `config.yaml` | **All configuration** in one file: paths, features, model, training, MLflow, segmenter, LLM, TTS, ports. It plays the role of `configs/` |
| `src/signs/` | ML package: features, augmentation, dataset, model, training, ONNX export, MLflow registration |
| `api/app/` | Prediction backend: FastAPI app, segmenter, state machine, ONNX inference, LLM and sentence logic, TTS client |
| `web/` | Prediction UI (HTML/CSS/JS, nginx config) |
| `tts/` | Bangla TTS microservice |
| `scripts/` | Data download and preparation, landmark extraction, demo sequences, sentence precompute, simulation |
| `tests/` | pytest suite (57 tests) and Playwright browser end-to-end test |
| `screenshots/` | Report figures: MLflow, app, Docker, training curves, confusion matrix |
| `mlflow/` | MLflow run history (`mlflow.db` and run artifacts), the equivalent of `mlruns/` |
| `models/` | Created locally by training and export (`models/champion/model.onnx`). Not committed |
| `data/` | Created locally by `make data`. Not committed |

The UI and serving code is split across `web/`, `api/` and `tts/` because each one is its own container. Together they fill the role of `app/`.

### 6.2 GitHub Rules

`.gitignore` excludes: the raw dataset and all derived data (`data/raw/`, `data/landmarks/`, `*.parquet`, `*.npz`, SQLite caches, demo landmark clips), the virtual environment (`.venv/`), caches (`__pycache__/`, `.pytest_cache/`, `.cache/`), logs, and large generated artifacts (`models/`, `*.onnx`, `*.pt`, the TTS audio cache, vendored MediaPipe files). No credentials are needed: the dataset downloads anonymously and all models are public.

**`mlflow/` is not ignored.** The MLflow database and run artifacts (configs, splits, metrics JSON, confusion matrices) are committed as evidence of training. Only the logged model weights under `mlflow/artifacts/*/models/` are excluded, because the BdSLW60 licence (CC BY-NC-ND) does not allow redistributing derived weights. Screenshots show only landmark skeletons and never dataset video frames.

### 6.3 Reproducibility

From a fresh clone, a reviewer follows the order below. The README gives the exact commands, each a single `make` target.

1. **Install dependencies.** Create the Python 3.11 environment with `uv` from the locked dependencies (or `pip install -r requirements.txt`), and install the Playwright browser for the end-to-end test.
2. **Fetch the dataset into `data/`.** The download script pulls BdSLW60 from Kaggle and builds the clip index, labels and signer split. The official MediaPipe landmark models are downloaded automatically, then landmarks are extracted for all clips.
3. **Train the model.** Start the MLflow server container, then run the held-out training (with test evaluation) followed by the final all-signer training.
4. **Review MLflow runs.** Open the MLflow UI on port 5050 to compare runs, metrics, confusion matrices and the registered model.
5. **Evaluate the model.** Test metrics are computed and logged at the end of the held-out run. Export checks ONNX parity and latency, registers the champion and copies it to `models/champion/`. The pytest suite and the WebSocket simulation check the whole pipeline.
6. **Run the Dockerized prediction app.** Turn on Docker Model Runner, build and start the Compose stack, and open `http://localhost:8080`. Use the Demo button, or allow the camera and sign.

Reproducibility relies on a fixed seed (42), a deterministic signer split saved to `split.json`, all hyperparameters in `config.yaml` (also logged to MLflow), locked dependency versions (`uv.lock`) and pinned container images.

---

## 7. Limitations and Future Work

### 7.1 Limitations

- **Small vocabulary:** only 60 isolated words, mostly nouns. The LLM has to guess verbs and tense, so some sentence options miss the intended meaning. Offering four options reduces this but does not remove it.
- **Isolated signs, not continuous signing:** the user must lower their hands between words. BdSL grammar and continuous sentences are not modelled.
- **Limited signer diversity:** 18 signers in fairly controlled recording conditions. Live accuracy for a new signer in poor light, with a cluttered background or with hands partly out of frame is below the 86.4 % held-out figure.
- **Confusable classes:** several food words (Data, Chips, Jujube, Grapes, Sugar) have low accuracy because their fine finger shapes are hard to tell apart from landmarks alone.
- **Overfitting gap:** about 98 % train accuracy against about 82 % validation accuracy.
- **LLM quality:** the 4B model sometimes returns non-Bangla script (about 1–5 % of the time; those replies fall back to templates) or awkward sentences. Three or more words always need a live LLM call (about 1 s).
- **No hyperparameter search:** the architecture and training settings were chosen by hand, and only one configuration was fully trained.
- **Platform:** developed and tested on Apple Silicon. The LLM depends on Docker Model Runner, and the licences limit the project to non-commercial use.

### 7.2 Future Improvements

- **More data and words:** add more BdSL vocabulary, especially verbs and question words, and more signers recorded in varied real-world conditions.
- **Continuous sign recognition:** move from isolated words to sentence-level recognition (e.g. CTC-based models), so the user does not need to pause between words.
- **Better models:** test ensembles, add hand-crop RGB features for confusable hand shapes, and try pretraining on larger sign-language landmark datasets.
- **Hyperparameter optimisation:** run a systematic search (e.g. Optuna) tracked as nested MLflow runs, with k-fold cross-validation over signers.
- **Better sentences:** fine-tune or prompt-tune a larger Bangla-capable LLM, and use user choices as preference data.
- **Explainability:** visualise attention over frames and landmarks to show which parts of a sign drive each prediction.
- **Deployment:** offer a GPU/cloud option and a mobile or on-device version, and add user studies with the Deaf community.

---

## 8. Conclusion

This project tackles the communication gap between BdSL signers and non-signers. It built a complete, locally running system that turns live signing into spoken Bangla sentences.

The core is a landmark-based **Transformer** trained on BdSLW60. It reaches **86.4 % top-1 and 95.1 % top-5 accuracy on signers it never saw**, runs in under a millisecond on CPU after ONNX export, and is tracked and versioned end to end in **MLflow**.

Around the classifier, a FastAPI backend segments the incoming signs in real time. A local LLM turns the recognised words into four natural sentences, and a Bangla TTS model speaks the one the user selects by holding up fingers. The **Dockerized prediction app** demonstrates this live in the browser: a camera-free Demo goes from signs (বাবা + চা) to the spoken sentence "বাবা চা খাবে।" in about two seconds.

Key lessons from the project:

- A **signer-independent split** is essential for an honest accuracy figure.
- Careful **feature normalisation and augmentation** matter as much as the model.
- **Experiment tracking and a model registry** make the step from training to serving traceable.
- Splitting the system into **containerised services with health checks and fallbacks** keeps the app usable when one component (camera, LLM or TTS) fails.

---

## Appendix

### A. Final Submission Checklist

- [x] Selected one approved project domain (computer vision / assistive technology: sign-language recognition).
- [x] Public GitHub repository is accessible: **https://github.com/IshrakHamim/signs-to-bangla**
- [x] Dataset is not committed to GitHub.
- [x] Data can be downloaded into `data/` (`make data`).
- [x] Training uses MLflow.
- [x] MLflow run folder (`mlflow/`, the equivalent of `mlruns/`) is included and not ignored.
- [x] At least two MLflow runs are logged (4 runs).
- [x] Report includes MLflow screenshots (Figures 1–3).
- [x] Prediction app supports sample input (live webcam, a recorded Demo sequence, and landmark upload via `POST /api/predict`).
- [x] Prediction app is served using Docker (Docker Compose: web, api, tts, mlflow).
- [x] Report includes Docker app screenshots (Figures 6–9).
- [x] Course techniques used are clearly mentioned (Section 3.1).
- [ ] Deadline is respected.

### B. Final Notes

This project is mandatory for certification. The author is ready to explain the code, the training pipeline, MLflow tracking, the Docker setup, the prediction app, the report screenshots and the final results at the project review.

**Licences and acknowledgements:** BdSLW60 dataset (CC BY-NC-ND 4.0); facebook/mms-tts-ben (CC BY-NC 4.0); Google MediaPipe (Apache 2.0); Gemma 3 (Gemma Terms of Use). This is non-commercial coursework.
