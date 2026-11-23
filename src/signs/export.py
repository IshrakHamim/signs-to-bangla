"""Export a trained checkpoint to ONNX (opset 17), check parity with PyTorch, time CPU inference.

Writes models/export/model.onnx and models/export/export.json (parity, latency, shapes).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import onnxruntime as ort
import torch

from signs.config import ROOT, load_config
from signs.dataset import LandmarkDataset, load_index
from signs.features import FEAT_DIM
from signs.model import build_model

OUT = ROOT / "models" / "export"
INPUT, OUTPUT = "features", "logits"


def export(checkpoint: str = "models/train/final_best.pt") -> dict:
    cfg = load_config()
    seq_len = cfg["features"]["seq_len"]
    model = build_model(cfg).eval()
    model.load_state_dict(torch.load(ROOT / checkpoint, map_location="cpu"))
    OUT.mkdir(parents=True, exist_ok=True)
    path, tmp = OUT / "model.onnx", OUT / "model.tmp.onnx"
    torch.onnx.export(model, (torch.zeros(1, seq_len, FEAT_DIM),), str(tmp), dynamo=False,
                      opset_version=17, input_names=[INPUT], output_names=[OUTPUT],
                      dynamic_axes={INPUT: {0: "batch"}, OUTPUT: {0: "batch"}})
    tmp.replace(path)

    # parity on real held-out clips (test signers), not just random input
    split = json.loads((ROOT / cfg["paths"]["split"]).read_text())
    ds = LandmarkDataset(load_index(split["test"]).head(256), augment=False, seq_len=seq_len)
    x = np.stack(ds.fixed)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = sess.run([OUTPUT], {INPUT: x})[0]
    max_diff = float(np.abs(ref - got).max())

    # latency: one clip per call, as the API runs it
    one = x[:1]
    for _ in range(10):
        sess.run([OUTPUT], {INPUT: one})
    times = []
    for i in range(200):
        t0 = time.perf_counter()
        sess.run([OUTPUT], {INPUT: x[i % len(x)][None]})
        times.append((time.perf_counter() - t0) * 1000)
    info = {"checkpoint": checkpoint, "opset": 17, "input": INPUT, "output": OUTPUT,
            "seq_len": seq_len, "feat_dim": FEAT_DIM, "num_classes": cfg["model"]["num_classes"],
            "parity_max_abs_diff": max_diff, "parity_ok": max_diff < 1e-4,
            "argmax_agree": float((ref.argmax(1) == got.argmax(1)).mean()),
            "latency_ms_p50": float(np.percentile(times, 50)),
            "latency_ms_p95": float(np.percentile(times, 95))}
    (OUT / "export.json").write_text(json.dumps(info, indent=1))
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="models/train/final_best.pt")
    info = export(ap.parse_args().checkpoint)
    print(json.dumps(info))
    if not info["parity_ok"]:
        raise SystemExit("ONNX parity check failed")


if __name__ == "__main__":
    main()
