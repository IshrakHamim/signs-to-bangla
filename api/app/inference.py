"""Champion ONNX classifier on CPU, using the exact training feature path (clip_features)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from signs.features import clip_features

from .segmenter import Frame, stack


class Classifier:
    def __init__(self, model_dir: Path):
        self.meta = json.loads((model_dir / "meta.json").read_text())
        self.labels: list[dict] = json.loads((model_dir / "labels.json").read_text())
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2  # tiny model; leave the CPU for MediaPipe/LLM
        self.sess = ort.InferenceSession(str(model_dir / "model.onnx"), opts,
                                         providers=["CPUExecutionProvider"])

    def predict_arrays(self, hands, hand_mask, pose, pose_mask, aspect: float, k: int = 5) -> list[dict]:
        """Raw clip arrays -> top-k [{id, word_bn, word_en, conf}] (softmax probabilities)."""
        x = clip_features(hands, hand_mask, pose, pose_mask, aspect, self.meta["seq_len"])
        logits = self.sess.run([self.meta["output"]], {self.meta["input"]: x[None]})[0][0]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        top = np.argsort(-p)[:k]
        return [{"id": int(i), "word_bn": self.labels[i]["bangla"], "word_en": self.labels[i]["english"],
                 "conf": round(float(p[i]), 4)} for i in top]

    def predict(self, frames: list[Frame], aspect: float, k: int = 5) -> list[dict]:
        return self.predict_arrays(*stack(frames), aspect, k)
