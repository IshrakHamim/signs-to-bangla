"""Train the sign classifier on MPS with MLflow tracking.

  --mode heldout : train on split.train signers, early-stop on split.val, test U4+U8 once at the end.
  --mode final   : train on all 18 signers for ceil(best heldout epoch * final_epoch_factor) epochs.
Resumable: models/train/<mode>_last.pt holds model/optimiser/scheduler/epoch and the MLflow run id.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from signs.config import ROOT, load_config
from signs.dataset import EpochSampler, LandmarkDataset, load_index
from signs.model import build_model

OUT = ROOT / "models" / "train"


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def lr_lambda(warmup_steps: int, total_steps: int):
    """Linear warm-up then cosine decay to 0, per optimiser step."""
    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return f


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


@torch.no_grad()
def predict(model: nn.Module, ds: LandmarkDataset, dev: torch.device) -> np.ndarray:
    """Logits for a non-augmented dataset, in dataset order."""
    model.eval()
    x = torch.from_numpy(np.stack(ds.fixed))
    out = [model(x[i:i + 256].to(dev)).float().cpu() for i in range(0, len(x), 256)]
    return torch.cat(out).numpy()


def evaluate(logits: np.ndarray, labels: np.ndarray) -> dict:
    top5 = np.argsort(-logits, axis=1)[:, :5]
    return {"acc": float((top5[:, 0] == labels).mean()),
            "top5": float((top5 == labels[:, None]).any(axis=1).mean())}


def log_confusion(logits: np.ndarray, labels: np.ndarray, names: list[str], prefix: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(names)
    cm = np.zeros((n, n), np.int64)
    np.add.at(cm, (labels, logits.argmax(1)), 1)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savetxt(OUT / f"{prefix}_confusion.csv", cm, fmt="%d", delimiter=",")
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues")
    ax.set_xticks(range(n), names, rotation=90, fontsize=6)
    ax.set_yticks(range(n), names, fontsize=6)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    fig.tight_layout()
    fig.savefig(OUT / f"{prefix}_confusion.png", dpi=120)
    plt.close(fig)
    mlflow.log_artifact(str(OUT / f"{prefix}_confusion.csv"))
    mlflow.log_artifact(str(OUT / f"{prefix}_confusion.png"))
    per_class = cm.diagonal() / np.maximum(cm.sum(1), 1)
    mlflow.log_dict({names[i]: float(per_class[i]) for i in range(n)}, f"{prefix}_per_class_acc.json")


def run(mode: str, limit: int | None, max_epochs: int | None) -> dict:
    cfg = load_config()
    tc = cfg["train"]
    split = json.loads((ROOT / cfg["paths"]["split"]).read_text())
    names = [f'{l["word"]} {l["english"]}' for l in json.loads((ROOT / cfg["paths"]["labels"]).read_text())]
    torch.manual_seed(tc["seed"])
    np.random.seed(tc["seed"])
    seq_len = cfg["features"]["seq_len"]
    tag = mode if limit is None else f"{mode}_smoke"
    OUT.mkdir(parents=True, exist_ok=True)

    if mode == "heldout":
        train_idx, val_idx = load_index(split["train"]), load_index(split["val"])
        epochs = max_epochs or tc["max_epochs"]
    else:
        train_idx, val_idx = load_index(), None
        epochs = max_epochs or math.ceil(json.loads((OUT / "heldout.json").read_text())["best_epoch"]
                                         * tc["final_epoch_factor"])
    if limit:
        train_idx = train_idx.sample(min(limit, len(train_idx)), random_state=0)
        val_idx = val_idx.sample(min(limit // 4, len(val_idx)), random_state=0) if val_idx is not None else None

    train_ds = LandmarkDataset(train_idx, augment=True, seq_len=seq_len, seed=tc["seed"])
    val_ds = LandmarkDataset(val_idx, augment=False, seq_len=seq_len) if val_idx is not None else None
    sampler = EpochSampler(len(train_ds), tc["seed"])
    workers = min(8, (os.cpu_count() or 2) - 1)
    loader = DataLoader(train_ds, tc["batch_size"], sampler=sampler, num_workers=workers,
                        persistent_workers=workers > 0, drop_last=True)

    dev = device()
    model = build_model(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    steps = len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(tc["warmup_epochs"] * steps, epochs * steps))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=tc["label_smoothing"])

    last_path, best_path = OUT / f"{tag}_last.pt", OUT / f"{tag}_best.pt"
    state = {"epoch": 0, "best_acc": -1.0, "best_epoch": 0, "run_id": None, "stopped": False}
    if last_path.exists():
        ck = torch.load(last_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
        print(f"resumed {tag} at epoch {state['epoch']}", flush=True)

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    with mlflow.start_run(run_id=state["run_id"], run_name=None if state["run_id"] else tag) as active:
        if state["run_id"] is None:
            state["run_id"] = active.info.run_id
            mlflow.log_params({"mode": mode, "epochs": epochs, "limit": limit or 0,
                               "train_clips": len(train_ds), "val_clips": len(val_ds) if val_ds else 0,
                               "device": dev.type, "seq_len": seq_len,
                               **{f"model.{k}": v for k, v in cfg["model"].items()},
                               **{f"train.{k}": v for k, v in tc.items()}})
            mlflow.log_artifact(str(ROOT / "config.yaml"))
            mlflow.log_artifact(str(ROOT / cfg["paths"]["split"]))
        for epoch in range(state["epoch"], 0 if state["stopped"] else epochs):
            t0 = time.time()
            model.train()
            sampler.set_epoch(epoch)
            total, correct, loss_sum = 0, 0, 0.0
            for x, y in loader:
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                logits = model(x)
                loss = loss_fn(logits, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                loss_sum += loss.item() * len(y)
                correct += (logits.argmax(1) == y).sum().item()
                total += len(y)
            metrics = {"train_loss": loss_sum / total, "train_acc": correct / total,
                       "lr": sched.get_last_lr()[0]}
            if val_ds is not None:
                vl = predict(model, val_ds, dev)
                ev = evaluate(vl, val_ds.labels)
                metrics.update(val_acc=ev["acc"], val_top5=ev["top5"])
                improved = ev["acc"] > state["best_acc"]
            else:
                improved = True  # final mode: the last epoch is the model
            if improved:
                state["best_acc"] = metrics.get("val_acc", metrics["train_acc"])
                state["best_epoch"] = epoch + 1
                atomic_save(model.state_dict(), best_path)
            state["epoch"] = epoch + 1
            state["stopped"] = val_ds is not None and epoch + 1 - state["best_epoch"] >= tc["patience"]
            mlflow.log_metrics(metrics, step=epoch + 1)
            atomic_save({"model": model.state_dict(), "opt": opt.state_dict(),
                         "sched": sched.state_dict(), "state": state}, last_path)
            print(f"[{time.strftime('%H:%M:%S')}] {tag} epoch {epoch + 1}/{epochs} "
                  + " ".join(f"{k} {v:.4f}" for k, v in metrics.items())
                  + f" best {state['best_acc']:.4f}@{state['best_epoch']} {time.time() - t0:.1f}s", flush=True)
            if state["stopped"]:
                print(f"early stop at epoch {epoch + 1}", flush=True)
                break

        result = {"mode": mode, "run_id": state["run_id"], "best_epoch": state["best_epoch"],
                  "epochs_run": state["epoch"], "best_val_acc": state["best_acc"] if val_ds else None,
                  "checkpoint": str(best_path.relative_to(ROOT))}
        mlflow.log_metric("best_epoch", state["best_epoch"])
        if mode == "heldout":
            model.load_state_dict(torch.load(best_path, map_location=dev))
            test_ds = LandmarkDataset(load_index(split["test"]), augment=False, seq_len=seq_len)
            tl = predict(model, test_ds, dev)
            ev = evaluate(tl, test_ds.labels)
            result.update(test_acc=ev["acc"], test_top5=ev["top5"], test_clips=len(test_ds))
            mlflow.log_metrics({"test_acc": ev["acc"], "test_top5": ev["top5"]})
            log_confusion(tl, test_ds.labels, names, f"{tag}_test")
            print(f"TEST {tag}: acc {ev['acc']:.4f} top5 {ev['top5']:.4f} on {len(test_ds)} clips", flush=True)
        out = OUT / f"{tag}.json"
        out.write_text(json.dumps(result, indent=1))
        mlflow.log_artifact(str(out))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["heldout", "final"], default="heldout")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: train on N clips")
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    print(json.dumps(run(a.mode, a.limit, a.epochs)))


if __name__ == "__main__":
    main()
