# Static page + same-origin reverse proxy (/api, /ws, /tts). Build context = repo root.
# Needs web/vendor + web/models (make web-vendor) and web/demo (make demo) before building.
FROM nginx:alpine
COPY web/ /usr/share/nginx/html/
RUN mkdir -p /etc/nginx/templates \
    && mv /usr/share/nginx/html/nginx.conf.template /etc/nginx/templates/default.conf.template \
    && rm -f /usr/share/nginx/html/Dockerfile \
    && test -f /usr/share/nginx/html/vendor/tasks-vision/vision_bundle.mjs \
    && test -f /usr/share/nginx/html/models/hand_landmarker.task \
    && test -f /usr/share/nginx/html/demo/index.json
ENV API_UPSTREAM=api:8000 TTS_UPSTREAM=tts:8001
