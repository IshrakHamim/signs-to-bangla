"""Copy the `champion` ONNX model from the MLflow registry plus labels.json into models/champion/."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mlflow  # noqa: E402

from signs.config import load_config  # noqa: E402


def main() -> None:
    cfg = load_config()
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    uri = f'models:/{cfg["mlflow"]["model_name"]}@{cfg["mlflow"]["alias"]}'
    dest = ROOT / cfg["paths"]["champion"]
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=tmp))
        onnx_files = list(local.rglob("*.onnx"))
        if len(onnx_files) != 1:
            raise SystemExit(f"expected one .onnx in {uri}, found {onnx_files}")
        shutil.copy(onnx_files[0], dest / "model.tmp")
        # must load on its own (no external weight files left behind in tmp)
        import onnxruntime as ort
        ort.InferenceSession(str(dest / "model.tmp"), providers=["CPUExecutionProvider"])
        (dest / "model.tmp").replace(dest / "model.onnx")
    shutil.copy(ROOT / cfg["paths"]["labels"], dest / "labels.json")
    version = mlflow.MlflowClient().get_model_version_by_alias(cfg["mlflow"]["model_name"], cfg["mlflow"]["alias"])
    export = json.loads((ROOT / "models" / "export" / "export.json").read_text()) \
        if (ROOT / "models" / "export" / "export.json").exists() else {}
    meta = {"uri": uri, "version": version.version, "run_id": version.run_id,
            **{k: export[k] for k in ("input", "output", "seq_len", "feat_dim", "num_classes") if k in export}}
    (dest / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
