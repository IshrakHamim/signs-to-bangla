#!/bin/bash
# Vendor @mediapipe/tasks-vision (JS bundle + WASM) into web/vendor and the same .task models
# used for training into web/models, so the page works offline. Version matches the Python
# mediapipe package. Idempotent.
set -e
cd "$(dirname "$0")/.."
VER=${MP_VERSION:-$(uv run python -c "import mediapipe; print(mediapipe.__version__)")}
DEST=web/vendor/tasks-vision
if [ ! -f "$DEST/.version" ] || [ "$(cat "$DEST/.version")" != "$VER" ]; then
  TMP=.cache/npm-mp && rm -rf "$TMP" && mkdir -p "$TMP"
  (cd "$TMP" && npm pack "@mediapipe/tasks-vision@$VER" --silent >/dev/null && tar xzf ./*.tgz)
  rm -rf "$DEST" && mkdir -p "$DEST/wasm"
  cp "$TMP/package/vision_bundle.mjs" "$DEST/"
  cp "$TMP"/package/wasm/vision_wasm_internal.{js,wasm} "$DEST/wasm/"
  echo "$VER" > "$DEST/.version"
fi
mkdir -p web/models
cp models/mediapipe/hand_landmarker.task models/mediapipe/pose_landmarker_full.task web/models/
echo "vendored tasks-vision $VER and $(ls web/models | wc -l | tr -d ' ') models"
