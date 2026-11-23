"""Log the exported ONNX model to the final training run, register it as `bdsl-landmarks`
and point the `champion` alias at the new version."""
from __future__ import annotations

import json

import mlflow
import onnx
from mlflow import MlflowClient

from signs.config import ROOT, load_config


def register() -> dict:
    cfg = load_config()["mlflow"]
    mlflow.set_tracking_uri(cfg["tracking_uri"])
    final = json.loads((ROOT / "models" / "train" / "final.json").read_text())
    heldout = json.loads((ROOT / "models" / "train" / "heldout.json").read_text())
    info = json.loads((ROOT / "models" / "export" / "export.json").read_text())
    with mlflow.start_run(run_id=final["run_id"]):
        mlflow.log_metrics({"onnx_parity_max_abs_diff": info["parity_max_abs_diff"],
                            "onnx_latency_ms_p50": info["latency_ms_p50"],
                            "heldout_test_acc": heldout["test_acc"]})
        mlflow.log_artifact(str(ROOT / "models" / "export" / "export.json"))
        mlflow.log_artifact(str(ROOT / load_config()["paths"]["labels"]))
        mv = mlflow.onnx.log_model(onnx.load(str(ROOT / "models" / "export" / "model.onnx")),
                                   name="model", registered_model_name=cfg["model_name"],
                                   save_as_external_data=False)  # one self-contained file
    client = MlflowClient()
    version = mv.registered_model_version
    client.set_registered_model_alias(cfg["model_name"], cfg["alias"], version)
    client.set_model_version_tag(cfg["model_name"], version, "heldout_test_acc", f'{heldout["test_acc"]:.4f}')
    return {"model": cfg["model_name"], "version": version, "alias": cfg["alias"], "run_id": final["run_id"]}


if __name__ == "__main__":
    print(json.dumps(register()))
