#!/usr/bin/env bash
# One-command start, like `npm run dev`: starts Docker if needed, builds and starts
# the stack, opens the app, streams logs. Ctrl+C stops everything.
set -euo pipefail
cd "$(dirname "$0")/.."

URL=http://localhost:8080

if ! docker info >/dev/null 2>&1; then
  echo "Starting Docker Desktop..."
  open -a Docker
  for _ in $(seq 1 60); do docker info >/dev/null 2>&1 && break; sleep 2; done
  docker info >/dev/null 2>&1 || { echo "Docker did not start. Open Docker Desktop and retry."; exit 1; }
fi

# Browser assets are only needed once.
[ -d web/vendor ] && [ -d web/models ] || bash scripts/vendor_web.sh
[ -f web/demo/index.json ] || uv run python scripts/make_demo_sequences.py

echo "Building and starting services (first run takes a few minutes)..."
docker compose up -d --build --wait

echo
echo "  Signs to Bangla is running at $URL   (MLflow: http://localhost:5050)"
echo "  Press Ctrl+C to stop."
echo
open "$URL" 2>/dev/null || true

stop() { echo; echo "Stopping..."; docker compose down; exit 0; }
trap stop INT TERM
docker compose logs -f --tail=0 api tts web &
wait $!
