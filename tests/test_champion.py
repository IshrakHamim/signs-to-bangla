"""Champion ONNX: raw test-signer landmarks -> features -> ONNX gives the right word, fast."""
import json
import time
from pathlib import Path

import numpy as np
import pytest

from signs.config import ROOT
from signs.dataset import load_index
from signs.features import clip_features

CHAMP = ROOT / "models" / "champion"
pytestmark = pytest.mark.skipif(not (CHAMP / "model.onnx").exists(), reason="no champion model")


def test_champion_end_to_end_latency_and_accuracy():
    import onnxruntime as ort

    meta = json.loads((CHAMP / "meta.json").read_text())
    sess = ort.InferenceSession(str(CHAMP / "model.onnx"), providers=["CPUExecutionProvider"])
    idx = load_index(json.loads((ROOT / "data" / "split.json").read_text())["test"]).sample(100, random_state=0)
    correct, times = 0, []
    for clip_id, label, aspect in zip(idx.clip_id, idx.label, idx.aspect):
        d = np.load(ROOT / "data" / "landmarks" / f"{clip_id}.npz")
        t0 = time.perf_counter()
        x = clip_features(d["hands"], d["hand_mask"], d["pose"], d["pose_mask"], aspect, meta["seq_len"])
        logits = sess.run([meta["output"]], {meta["input"]: x[None]})[0]
        times.append((time.perf_counter() - t0) * 1000)
        correct += int(logits.argmax() == label)
    assert np.median(times) < 20, f"median {np.median(times):.1f} ms"
    assert correct >= 80  # the final model has seen these signers; held-out accuracy is 86%
    assert len(json.loads((CHAMP / "labels.json").read_text())) == meta["num_classes"]
