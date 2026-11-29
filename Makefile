# Signs to Bangla — common commands. Targets are filled in as milestones land.
PY := uv run python
export PYTORCH_ENABLE_MPS_FALLBACK := 1

.PHONY: dev setup data mediapipe-models landmarks train export demo api tts tts-model web-vendor web-dev web-dev-stop test-video up down simulate-dev test simulate e2e mlflow

# One command: start everything, open the app, stream logs. Ctrl+C stops it.
dev:
	bash scripts/dev.sh

setup:
	uv venv --python 3.11
	uv pip install -e .
	uv run playwright install chromium

data:
	bash scripts/download_data.sh
	$(PY) scripts/prepare_data.py

MP_URL := https://storage.googleapis.com/mediapipe-models
mediapipe-models:
	mkdir -p models/mediapipe
	[ -f models/mediapipe/hand_landmarker.task ] || curl -fL -o models/mediapipe/hand_landmarker.task \
	  $(MP_URL)/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
	[ -f models/mediapipe/pose_landmarker_full.task ] || curl -fL -o models/mediapipe/pose_landmarker_full.task \
	  $(MP_URL)/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task

landmarks: mediapipe-models
	$(PY) scripts/extract_landmarks.py

train:
	$(PY) -m signs.train --mode heldout
	$(PY) -m signs.train --mode final

export:
	$(PY) -m signs.export
	$(PY) -m signs.register
	$(PY) scripts/pull_champion.py

demo:
	$(PY) scripts/make_demo_sequences.py

web-vendor: mediapipe-models
	bash scripts/vendor_web.sh

# Host dev: nginx in Docker serves web/ on :8080 and proxies to `make api` (:8000) + `make tts` (:8001).
web-dev: web-vendor
	docker rm -f signs-web-dev >/dev/null 2>&1 || true
	docker run -d --name signs-web-dev -p 8080:80 -v "$(CURDIR)/web:/usr/share/nginx/html:ro" \
	  -v "$(CURDIR)/web/nginx.conf.template:/etc/nginx/templates/default.conf.template:ro" \
	  -e API_UPSTREAM=host.docker.internal:8000 -e TTS_UPSTREAM=host.docker.internal:8001 nginx:alpine

web-dev-stop:
	docker rm -f signs-web-dev

test-video:
	$(PY) scripts/make_test_video.py

api:
	uv run uvicorn api.app.main:app --port 8000

mlflow:
	docker compose up -d mlflow

# Full stack on http://localhost:8080 (needs models/champion from `make export`).
up: web-vendor demo
	docker compose up -d --build

down:
	docker compose down

test:
	uv run pytest -q

simulate:
	$(PY) scripts/simulate.py --url ws://localhost:8080/ws/stream --audio-base http://localhost:8080

simulate-dev:
	$(PY) scripts/simulate.py

e2e:
	uv run pytest -q tests/test_e2e_browser.py

tts:
	HF_HUB_OFFLINE=1 uv run uvicorn tts.app:app --port 8001

tts-model:
	$(PY) -c "from huggingface_hub import snapshot_download; snapshot_download('facebook/mms-tts-ben', local_dir='models/tts/mms-tts-ben', allow_patterns=['*.json','*.safetensors','*.txt','*.model'])"
