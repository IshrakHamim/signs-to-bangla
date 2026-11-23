# Signs to Bangla
Real-time BdSL (BdSLW60, 60 words) webcam signs → Bangla words → 4 LLM sentence options → chosen one spoken (MMS-TTS).
All local: MediaPipe landmarks, Transformer (MPS train, ONNX CPU serve), Docker Model Runner LLM, `docker compose up`.

**Read `PROGRESS.md` first.** Full spec: `PROMPT.md` (read only the sections you need; section 2 = fixed decisions).

## Session rules
- Never ask the user; pick the standard option, log one line in `DECISIONS.md` (`- <date> <decision> — <reason>`).
- Needs the user → exact fix in `NEEDS_USER.md`, keep going; `STATUS: BLOCKED` only if nothing is left.
- One milestone per session. When "Done when" passes: update `PROGRESS.md` (<60 lines, fixed shape), `git add -A && git commit -m "M<n>: ..."`, end with 3 lines. Never push.
- No subagents. Redirect big output to `logs/` and `tail -n 20`. Small targeted edits. Web only for packages/models/data.
- Stay in this folder, no sudo, never commit data/landmarks/models/mlflow store.

## Long jobs (> 8 min), when `OVERNIGHT_RUNNER=1`
1. Time it on a tiny subset in the foreground.
2. Write `.overnight/job.sh` (bash, `set -e`, cd to root, resumable, atomic outputs, progress lines).
3. `STATUS: JOB` + precise `NEXT_STEP` in `PROGRESS.md`, commit, end turn.
4. Next session: read `.overnight/last_job.txt` and `tail -n 40` of its log only.
Commands of 2–8 min: run in the foreground with a long timeout.

## Quality loop (after each module)
`git diff --stat` + review changed files (spec, edge cases, interfaces, no runtime network except local LLM/TTS, real tests) → fix → run tests → one line in `logs/reviews.md`.

## Key paths and commands
- Python: `uv run ...` (venv `.venv`, py3.11). `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- Config: `config.yaml` (all tunables, ports). Code: `src/signs/`, `api/app/`, `tts/`, `web/`, `scripts/`, `tests/`.
- Data: `data/raw/` (BdSLW60, `.extracted` marker), `data/landmarks/`, `data/labels.json`, `data/split.json`.
- Models: `models/mediapipe/*.task`, `models/champion/model.onnx`.
- MLflow: `docker compose up -d mlflow` → http://localhost:5050 (host 5000 is taken by macOS AirPlay).
- LLM: host `http://localhost:12434/engines/v1`; `docker model list`.
- `make test | simulate | e2e | up | down`.
