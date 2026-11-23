# Signs to Bangla — common commands. Targets are filled in as milestones land.
PY := uv run python
export PYTORCH_ENABLE_MPS_FALLBACK := 1

.PHONY: setup data landmarks train export demo api up down test simulate e2e mlflow

setup:
	uv venv --python 3.11
	uv pip install -e .
	uv run playwright install chromium

data:
	bash scripts/download_data.sh
	$(PY) scripts/prepare_data.py

landmarks:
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

api:
	uv run uvicorn api.app.main:app --port 8000

mlflow:
	docker compose up -d mlflow

up:
	docker compose up -d --build

down:
	docker compose down

test:
	uv run pytest -q

simulate:
	$(PY) scripts/simulate.py

e2e:
	uv run pytest -q tests/test_e2e_browser.py
