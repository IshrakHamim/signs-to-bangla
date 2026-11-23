"""Browser end-to-end test: Chromium with a fake camera fed from a test-signer clip.

Needs the stack on E2E_URL (default http://localhost:8080: nginx -> api + tts), the vendored
MediaPipe files (scripts/vendor_web.sh) and web/demo (make demo). Skips if the page is down.
Checks: landmarks are detected from the camera, at least one `word` event arrives, the Demo
flow reaches `speak`, and there are no console errors. Saves docs/screenshot.png.
"""
from __future__ import annotations

import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
URL = os.environ.get("E2E_URL", "http://localhost:8080")
Y4M = ROOT / "docs" / "test_clip.y4m"


def _up() -> bool:
    try:
        with urllib.request.urlopen(URL + "/api/health", timeout=3) as r:
            return r.status == 200
    except OSError:
        return False


@pytest.fixture(scope="module")
def fake_camera() -> Path:
    if not Y4M.exists():
        if not (ROOT / "data/raw/.extracted").exists():
            pytest.skip("no test clip and no dataset to make one")
        subprocess.run([sys.executable, str(ROOT / "scripts/make_test_video.py")], check=True)
    return Y4M


def test_browser_flow(fake_camera: Path) -> None:
    if not _up():
        pytest.skip(f"stack not running on {URL}")
    from playwright.sync_api import sync_playwright

    errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=[
            "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
            f"--use-file-for-fake-video-capture={fake_camera}",
            "--autoplay-policy=no-user-gesture-required",
            "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist",
        ])
        page = browser.new_page(viewport={"width": 1440, "height": 860})
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(URL)

        # 1) MediaPipe finds hands in the fake camera feed.
        page.wait_for_function("window.signsApp && window.signsApp.handFrames >= 10", timeout=90_000)
        # 2) The looping clip (one sign, rest before/after) produces a recognised word.
        page.wait_for_function("window.signsApp.log.includes('word')", timeout=90_000)

        # 3) Demo: replays বাবা + চা, gets 4 options, auto-picks 1, speaks it.
        page.wait_for_function("!document.getElementById('demo-btn').disabled", timeout=10_000)
        start = page.evaluate("window.signsApp.log.length")
        page.click("#demo-btn")
        page.wait_for_function(
            f"window.signsApp.log.slice({start}).includes('sentence_options')", timeout=60_000)
        assert page.locator("#options li .text").count() == 4
        page.wait_for_function(f"window.signsApp.log.slice({start}).includes('speak')", timeout=30_000)
        page.wait_for_timeout(600)  # let the spoken text render before the screenshot
        assert page.inner_text("#spoken").strip()
        (ROOT / "docs").mkdir(exist_ok=True)
        page.screenshot(path=str(ROOT / "docs" / "screenshot.png"))
        log = page.evaluate("window.signsApp.log")
        badges = page.locator(".badge").all_inner_texts()
        browser.close()

    print("events:", log[-25:])
    print("badges:", badges)
    assert not errors, f"console errors: {errors}"
