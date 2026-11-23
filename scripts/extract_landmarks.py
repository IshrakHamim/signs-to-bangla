"""M2: MediaPipe Tasks (VIDEO mode) hand + pose landmarks for every clip in data/clips.parquet.

One worker per video (decoded once, sequentially), fresh landmarkers per clip so
tracking never leaks between trials. Output: data/landmarks/<clip_id>.npz (float16,
layout in signs.features), data/landmarks/manifest.parquet, failures in
logs/landmark_failures.jsonl. Resumable: clips with an existing .npz are skipped.

  uv run python scripts/extract_landmarks.py [--limit-clips N] [--workers N]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from signs.features import POSE_POINTS, assign_hands, body_centre_x  # noqa: E402

MP_DIR = ROOT / "models" / "mediapipe"
OUT = ROOT / "data" / "landmarks"
FAIL_LOG = ROOT / "logs" / "landmark_failures.jsonl"


def _landmarkers():
    """Fresh HandLandmarker (2 hands) + PoseLandmarker (full) in VIDEO mode."""
    from mediapipe.tasks.python import BaseOptions, vision

    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MP_DIR / "hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_hands=2))
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MP_DIR / "pose_landmarker_full.task")),
        running_mode=vision.RunningMode.VIDEO, num_poses=1))
    return hand, pose


def _frame_landmarks(hand, pose, rgb: np.ndarray, ts_ms: int):
    """Landmarks of one RGB frame -> (hands(2,21,3), hand_mask(2), pose(9,3), pose_found)."""
    import mediapipe as mp

    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    pr = pose.detect_for_video(img, ts_ms)
    hr = hand.detect_for_video(img, ts_ms)
    pose33 = None
    if pr.pose_landmarks:
        pose33 = np.array([[p.x, p.y, p.z] for p in pr.pose_landmarks[0]], np.float32)
    hands = [np.array([[p.x, p.y, p.z] for p in h], np.float32) for h in hr.hand_landmarks]
    hxyz, hmask = assign_hands(hands, body_centre_x(pose33))
    pxyz = pose33[POSE_POINTS] if pose33 is not None else np.zeros((len(POSE_POINTS), 3), np.float32)
    return hxyz, hmask, pxyz, pose33 is not None


def _save(clip_id: str, frames: list) -> dict:
    """Stack per-frame results, write <clip_id>.npz atomically, return manifest stats."""
    hands, hmask, pose, pmask = (np.stack(x) for x in zip(*frames))
    tmp = OUT / f"{clip_id}.tmp.npz"
    np.savez_compressed(tmp, hands=hands.astype(np.float16), hand_mask=hmask.astype(np.uint8),
                        pose=pose.astype(np.float16), pose_mask=pmask.astype(np.uint8))
    os.replace(tmp, OUT / f"{clip_id}.npz")
    return _stats(clip_id, hmask, pmask)


def _stats(clip_id: str, hmask: np.ndarray, pmask: np.ndarray) -> dict:
    return {"clip_id": clip_id, "n_frames": int(len(hmask)),
            "hand_rate": float(hmask.max(1).mean()),      # frames with >= 1 hand
            "slot0_rate": float(hmask[:, 0].mean()), "slot1_rate": float(hmask[:, 1].mean()),
            "pose_rate": float(np.asarray(pmask, np.float32).mean())}


def process_video(video: str, clips: list[dict]) -> tuple[list[dict], list[dict]]:
    """Decode one video once; extract every pending clip (frame range start..end inclusive)."""
    import cv2

    done, failed = [], []
    clips = sorted(clips, key=lambda c: c["start"])
    cap = cv2.VideoCapture(str(ROOT / video))
    try:
        if not cap.isOpened():
            raise RuntimeError("cannot open video")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        idx = 0  # index of the next frame cap will return
        for c in clips:
            try:
                if c["start"] < idx:  # overlapping trials: rewind
                    cap.set(cv2.CAP_PROP_POS_FRAMES, c["start"])
                    idx = c["start"]
                while idx < c["start"]:
                    cap.grab()
                    idx += 1
                hand, pose = _landmarkers()
                frames = []
                with hand, pose:
                    for f in range(c["start"], c["end"] + 1):
                        ok, bgr = cap.read()
                        idx += 1
                        if not ok:
                            break
                        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
                        frames.append(_frame_landmarks(hand, pose, rgb, int(f * 1000 / fps)))
                if len(frames) < 2:
                    raise RuntimeError(f"only {len(frames)} frames decoded")
                done.append(_save(c["clip_id"], frames))
            except Exception as e:  # one bad clip must not kill the video
                failed.append({"clip_id": c["clip_id"], "video": video, "error": repr(e)})
    except Exception as e:
        failed += [{"clip_id": c["clip_id"], "video": video, "error": repr(e),
                    "trace": traceback.format_exc(limit=2)} for c in clips]
    finally:
        cap.release()
    return done, failed


def build_manifest(clips: pd.DataFrame) -> pd.DataFrame:
    """Manifest over every clip: stats from the .npz files, ok=False where missing."""
    rows = []
    for c in clips.itertuples():
        p = OUT / f"{c.clip_id}.npz"
        if p.exists():
            z = np.load(p)
            rows.append(_stats(c.clip_id, z["hand_mask"], z["pose_mask"]) | {"ok": True})
        else:
            rows.append({"clip_id": c.clip_id, "ok": False})
    m = clips[["clip_id", "label", "signer"]].merge(pd.DataFrame(rows), on="clip_id")
    tmp = OUT / "manifest.tmp.parquet"
    m.to_parquet(tmp, index=False)
    os.replace(tmp, OUT / "manifest.parquet")
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-clips", type=int, default=0, help="only the first N clips (testing)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    FAIL_LOG.parent.mkdir(parents=True, exist_ok=True)
    for t in OUT.glob("*.tmp.npz"):  # leftovers of an interrupted run
        t.unlink()
    clips = pd.read_parquet(ROOT / "data" / "clips.parquet")
    if args.limit_clips:
        clips = clips.head(args.limit_clips)
    todo = clips[[not (OUT / f"{c}.npz").exists() for c in clips.clip_id]]
    by_video = {v: g.to_dict("records") for v, g in todo.groupby("video")}
    print(f"clips {len(clips)} | pending {len(todo)} in {len(by_video)} videos | workers {args.workers}",
          flush=True)

    t0, n_done, n_fail, last = time.time(), 0, 0, 0.0
    with ProcessPoolExecutor(args.workers) as ex, FAIL_LOG.open("a") as flog:
        futs = [ex.submit(process_video, v, cs) for v, cs in by_video.items()]
        for i, fut in enumerate(as_completed(futs), 1):
            done, failed = fut.result()
            n_done += len(done)
            n_fail += len(failed)
            for f in failed:
                flog.write(json.dumps(f) + "\n")
            flog.flush()
            if time.time() - last > 60 or i == len(futs):
                last, el = time.time(), time.time() - t0
                eta = el / max(n_done + n_fail, 1) * (len(todo) - n_done - n_fail)
                print(f"[{time.strftime('%H:%M:%S')}] videos {i}/{len(futs)} clips ok {n_done} "
                      f"fail {n_fail} elapsed {el / 60:.1f}m eta {eta / 60:.1f}m", flush=True)

    m = build_manifest(clips)
    ok = m.ok.mean()
    print(f"manifest: {int(m.ok.sum())}/{len(m)} clips ok ({ok:.2%}); "
          f"mean hand_rate {m.hand_rate.mean():.3f}; clips with hand_rate<0.5: "
          f"{int((m.hand_rate < 0.5).sum())}; seconds {time.time() - t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
