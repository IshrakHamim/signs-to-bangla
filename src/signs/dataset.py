"""Landmark clips -> torch Dataset. All clips are preloaded (about 100 MB) as body-frame arrays."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler

from signs.augment import augment_features
from signs.config import ROOT, load_config
from signs.features import clip_features, frame_features, resample_clip, to_body_frame, uniform_positions

ASPECT_CACHE = ROOT / "data" / "video_aspect.json"


def video_aspects(videos: list[str]) -> dict[str, float]:
    """Frame width / height per source video (landmark x and y are normalised separately).
    Read once with OpenCV and cached in data/video_aspect.json."""
    cache = json.loads(ASPECT_CACHE.read_text()) if ASPECT_CACHE.exists() else {}
    missing = sorted(set(videos) - set(cache))
    if missing:
        import cv2

        def probe(v: str) -> float:
            cap = cv2.VideoCapture(str(ROOT / v))
            w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            cap.release()
            return float(w / h) if w and h else 16 / 9

        with ThreadPoolExecutor(8) as ex:
            cache.update(zip(missing, ex.map(probe, missing)))
        tmp = ASPECT_CACHE.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, indent=0))
        tmp.replace(ASPECT_CACHE)
    return {v: cache[v] for v in videos}


def load_index(signers: list[str] | None = None) -> pd.DataFrame:
    """Manifest rows with ok landmarks (optionally only some signers), plus each clip's aspect."""
    cfg = load_config()
    man = pd.read_parquet(ROOT / cfg["paths"]["landmarks"] / "manifest.parquet")
    clips = pd.read_parquet(ROOT / "data" / "clips.parquet")[["clip_id", "video"]]
    df = man[man.ok].merge(clips, on="clip_id")
    if signers is not None:
        df = df[df.signer.isin(signers)]
    aspects = video_aspects(df.video.unique().tolist())
    df = df.assign(aspect=df.video.map(aspects))
    return df.sort_values("clip_id").reset_index(drop=True)


def load_clip(path: Path, aspect: float) -> tuple[np.ndarray, ...]:
    d = np.load(path)
    hm, pm = d["hand_mask"].astype(np.float32), d["pose_mask"].astype(np.float32)
    h, p = to_body_frame(d["hands"], hm, d["pose"], pm, aspect)
    return h, hm, p, pm


class LandmarkDataset(Dataset):
    """Yields (features (seq_len, FEAT_DIM) float32, label int64)."""

    def __init__(self, index: pd.DataFrame, augment: bool, seq_len: int = 64, seed: int = 42):
        root = ROOT / load_config()["paths"]["landmarks"]
        self.labels = index.label.to_numpy(np.int64)
        self.augment, self.seq_len, self.seed = augment, seq_len, seed
        self.clips = [load_clip(root / f"{c}.npz", a) for c, a in zip(index.clip_id, index.aspect)]
        if not augment:  # fixed features: compute once
            self.fixed = [self._plain(c) for c in self.clips]

    def _plain(self, clip) -> np.ndarray:
        h, hm, p, pm = clip
        h, m, p = resample_clip(h, hm, p, pm, uniform_positions(len(h), self.seq_len))
        return frame_features(h, m, p)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, key: int):
        # EpochSampler passes epoch * N + i so augmentation is seeded per (epoch, item):
        # reproducible with persistent workers and any worker scheduling.
        epoch, i = divmod(int(key), len(self))
        if self.augment:
            rng = np.random.default_rng((self.seed, epoch, i))
            x = augment_features(*self.clips[i], rng, self.seq_len)
        else:
            x = self.fixed[i]
        return torch.from_numpy(x), int(self.labels[i])


class EpochSampler(Sampler[int]):
    """Seeded shuffle per epoch; yields epoch * n + i (see LandmarkDataset.__getitem__)."""

    def __init__(self, n: int, seed: int = 42):
        self.n, self.seed, self.epoch = n, seed, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        order = np.random.default_rng((self.seed, self.epoch)).permutation(self.n)
        return iter((self.epoch * self.n + order).tolist())

    def __len__(self) -> int:
        return self.n


__all__ = ["EpochSampler", "LandmarkDataset", "load_index", "video_aspects", "clip_features"]
