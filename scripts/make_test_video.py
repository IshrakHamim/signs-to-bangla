"""Cut a dataset video span (one test-signer sign with rest before/after) into a .y4m for
Chromium's fake camera (--use-file-for-fake-video-capture). Writes docs/test_clip.y4m (gitignored).

Uses OpenCV for decoding and writes YUV4MPEG2 (I420) directly, so no ffmpeg binary is needed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def write_y4m(src: Path, start: int, end: int, out: Path, width: int, fps: int) -> int:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {src}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    tmp = out.with_suffix(".tmp")
    n = 0
    with tmp.open("wb") as f:
        for _ in range(start, end + 1):
            ok, bgr = cap.read()
            if not ok:
                break
            h = round(bgr.shape[0] * width / bgr.shape[1] / 2) * 2
            bgr = cv2.resize(bgr, (width, h), interpolation=cv2.INTER_AREA)
            if n == 0:
                f.write(f"YUV4MPEG2 W{width} H{h} F{fps}:1 Ip A1:1 C420jpeg\n".encode())
            f.write(b"FRAME\n" + cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).tobytes())
            n += 1
    cap.release()
    tmp.replace(out)
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", default="data/raw/W1-2/U8W1F.mp4")  # বাবা by test signer U8
    ap.add_argument("--start", type=int, default=860)   # clip U8W1F_R09 is frames 905-953
    ap.add_argument("--end", type=int, default=1005)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default="docs/test_clip.y4m")
    a = ap.parse_args()
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    n = write_y4m(ROOT / a.video, a.start, a.end, out, a.width, a.fps)
    print(f"wrote {n} frames to {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
