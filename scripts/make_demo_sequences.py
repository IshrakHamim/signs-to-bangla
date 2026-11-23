"""Export ~8 test-signer (U4/U8) clips as client-format frame streams to web/demo/*.json.

Each file: {clip_id, label, word_bn, word_en, aspect, fps, frames: [{t, hands, pose}]} in
exactly the WebSocket frame format (hands = [21x3 | null] x 2, pose = 33x3 with the 9
stored points filled). Only clips that the live segmenter + champion recognise confidently
are kept, so the demo and simulate.py are reliable. Files are gitignored (dataset licence).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from api.app.inference import Classifier  # noqa: E402
from api.app.segmenter import Segmenter, parse_frame  # noqa: E402
from signs.config import load_config  # noqa: E402
from signs.dataset import load_index  # noqa: E402
from signs.features import POSE_POINTS  # noqa: E402

OUT = ROOT / "web" / "demo"
FPS = 30
# Family + food words make natural demo sentences (e.g. বাবা + চা).
WANTED = ["Father", "Mother", "Tea", "Rice", "Brother", "Mango", "Doctor", "Sister"]


def to_messages(d: dict) -> list[dict]:
    msgs = []
    for i in range(len(d["hands"])):
        hands = [d["hands"][i, s].astype(float).round(4).tolist() if d["hand_mask"][i, s] else None
                 for s in range(2)]
        pose = None
        if d["pose_mask"][i]:
            p = np.zeros((33, 3))
            p[POSE_POINTS] = d["pose"][i].astype(float)
            pose = p.round(4).tolist()
        msgs.append({"t": round(i * 1000 / FPS, 1), "hands": hands, "pose": pose})
    return msgs


def live_prediction(clf: Classifier, msgs: list[dict], aspect: float, seg_cfg: dict) -> dict | None:
    """Run the clip + 20 rest frames through the live segmenter; the single sign's top-1."""
    seg = Segmenter(**seg_cfg)
    rest = {"t": 0, "hands": [None, None], "pose": msgs[-1]["pose"]}
    signs = [e for m in msgs + [rest] * 20 if (e := seg.push(parse_frame(m))) and e.kind == "sign"]
    return clf.predict(signs[0].frames, aspect, 1)[0] if len(signs) == 1 else None


def main() -> None:
    cfg = load_config()
    clf = Classifier(ROOT / cfg["paths"]["champion"])
    by_en = {l["english"]: l for l in clf.labels}
    split = json.loads((ROOT / cfg["paths"]["split"]).read_text())
    idx = load_index(split["test"]).sort_values("hand_rate", ascending=False)
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    for en in WANTED:
        lab = by_en[en]
        for row in idx[idx.label == lab["id"]].head(15).itertuples():
            d = dict(np.load(ROOT / cfg["paths"]["landmarks"] / f"{row.clip_id}.npz"))
            msgs = to_messages(d)
            pred = live_prediction(clf, msgs, row.aspect, cfg["segmenter"])
            if pred and pred["id"] == lab["id"] and pred["conf"] >= 0.6:
                doc = {"clip_id": row.clip_id, "label": lab["id"], "word_bn": lab["bangla"],
                       "word_en": en, "aspect": round(float(row.aspect), 4), "fps": FPS, "frames": msgs}
                (OUT / f"{row.clip_id}.json").write_text(json.dumps(doc, ensure_ascii=False))
                index.append({k: doc[k] for k in ("clip_id", "label", "word_bn", "word_en")}
                             | {"file": f"{row.clip_id}.json", "conf": pred["conf"]})
                print(f"{en:10s} {row.clip_id} conf {pred['conf']:.2f}")
                break
        else:
            print(f"{en:10s} no confident clip")
    (OUT / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1))
    print(f"wrote {len(index)} demo sequences to {OUT}")


if __name__ == "__main__":
    main()
