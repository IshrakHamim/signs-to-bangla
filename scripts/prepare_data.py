"""M1: build data/labels.json, data/split.json and data/clips.parquet from BdSLW60.

BdSLW60 ships long per-signer videos (one per word × signer × hand orientation)
plus `output1.json` annotations with the start/end frame of every trial. Each
trial is one sign instance ("clip"); clips.parquet lists them for M2.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]

# (dataset word id, English, Bangla) in the class order of BdSLW60.pdf (class 0..59).
WORDS: list[tuple[str, str, str]] = [
    ("W1", "Father", "বাবা"), ("W2", "Relatives", "আত্মীয়"), ("W3", "Brother", "ভাই"),
    ("W4", "Sister", "বোন"), ("W5", "Wife", "বউ"), ("W6", "Paternal uncle", "চাচা"),
    ("W7", "Paternal aunt", "চাচী"), ("W8", "Grandfather", "দাদা"), ("W9", "Grandmother", "দাদী"),
    ("W10", "Responsibility", "দায়িত্ব"), ("W11", "Brother-in-law", "দেবর"),
    ("W12", "Sister's husband", "দুলাভাই"), ("W19", "Daughter", "কন্যা"), ("W20", "Mother", "মা"),
    ("W37", "Mango", "আম"), ("W38", "Potato", "আলু"), ("W39", "Pineapple", "আনারস"),
    ("W40", "Grapes", "আঙুর"), ("W41", "Apple", "আপেল"), ("W42", "Biscuits", "বিস্কুট"),
    ("W43", "Jujube", "বরই"), ("W44", "Cake", "কেক"), ("W45", "Tea", "চা"), ("W46", "Rice", "চাল"),
    ("W47", "Sugar", "চিনি"), ("W48", "Chips", "চিপস"), ("W49", "Chocolate", "চকলেট"),
    ("W50", "Lentils", "ডাল"), ("W91", "Button", "বোতাম"), ("W92", "Cap", "টুপি"),
    ("W93", "Shawl", "চাদর"), ("W94", "Comb", "চিরুনি"), ("W95", "Spectacles", "চশমা"),
    ("W96", "Bangles", "চুড়ি"), ("W97", "Clip", "ক্লিপ"), ("W98", "Cream", "ক্রিম"),
    ("W99", "Data", "তথ্য"), ("W100", "Indebted", "দেনাদার"), ("W111", "Twin", "যমজ"),
    ("W112", "Shoe", "জুতা"), ("W211", "Toothpaste", "টুথপেস্ট"), ("W212", "T-shirt", "টি-শার্ট"),
    ("W213", "Tubelight", "টিউবলাইট"), ("W214", "Television", "টিভি"),
    ("W215", "Air conditioner", "এসি"), ("W216", "Apartment", "অ্যাপার্টমেন্ট"),
    ("W217", "Audio cassette", "অডিও ক্যাসেট"), ("W218", "Mirror", "আয়না"),
    ("W219", "Bucket", "বালতি"), ("W220", "Sand", "বালু"), ("W351", "AIDS", "এইডস"),
    ("W352", "Arthritis", "বাত"), ("W353", "Bandage", "ব্যান্ডেজ"), ("W354", "Capsule", "ক্যাপসুল"),
    ("W355", "Treatment", "চিকিৎসা"), ("W356", "Conjunctivitis", "চোখ ওঠা"),
    ("W357", "Dengue", "ডেঙ্গু"), ("W358", "Doctor", "ডাক্তার"), ("W359", "Bite", "দংশন"),
    ("W360", "Weak", "দুর্বল"),
]

MIN_VAL_SIGNER_CLIPS = 500  # only "full" signers (all 60 words) are eligible for validation


def load_clips(raw: Path) -> pd.DataFrame:
    """One row per annotated trial across all `W*/output1.json` files."""
    rows = []
    for folder in sorted(raw.glob("W*")):
        ann = json.loads((folder / "output1.json").read_text())
        for word, users in ann.items():
            for user, orients in users.items():
                for orient, files in orients.items():
                    for fname, meta in files.items():
                        video = folder / f"{fname}.mp4"
                        if not video.exists():
                            raise FileNotFoundError(video)
                        for idx, t in sorted(meta["trials"].items(), key=lambda kv: int(kv[0])):
                            start, end = int(t["starting"]), int(t["ending"])
                            if end <= start:
                                continue
                            rows.append({
                                "clip_id": f"{fname}_{orient[0]}{int(idx):02d}",
                                "word": word, "signer": user, "orientation": orient,
                                "folder": folder.name, "video": str(video.relative_to(ROOT)),
                                "fps_annotated": int(meta["FrameRate"]),
                                "start": start, "end": end,
                            })
    df = pd.DataFrame(rows)
    assert df.clip_id.is_unique, "clip ids must be unique"
    return df


def make_labels(clips: pd.DataFrame) -> list[dict]:
    folder_of = clips.groupby("word").folder.first().to_dict()
    assert set(folder_of) == {w for w, _, _ in WORDS}, "word list does not match the annotations"
    return [{"id": i, "word": w, "folder": folder_of[w], "english": en, "bangla": bn}
            for i, (w, en, bn) in enumerate(WORDS)]


def make_split(clips: pd.DataFrame, test: list[str], seed: int) -> dict:
    per_signer = clips.signer.value_counts()
    eligible = sorted((s for s, n in per_signer.items()
                       if n >= MIN_VAL_SIGNER_CLIPS and s not in test), key=lambda s: int(s[1:]))
    val = sorted(random.Random(seed).sample(eligible, 2), key=lambda s: int(s[1:]))
    train = sorted(set(per_signer.index) - set(test) - set(val), key=lambda s: int(s[1:]))
    split = {"train": train, "val": val, "test": test}
    split["counts"] = {k: int(clips.signer.isin(v).sum()) for k, v in split.items()}
    return split


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    raw = ROOT / cfg["paths"]["raw"]
    clips = load_clips(raw)
    labels = make_labels(clips)
    clips["label"] = clips.word.map({l["word"]: l["id"] for l in labels})
    split = make_split(clips, cfg["train"]["test_signers"], cfg["train"]["seed"])

    (ROOT / cfg["paths"]["labels"]).write_text(json.dumps(labels, ensure_ascii=False, indent=1))
    (ROOT / cfg["paths"]["split"]).write_text(json.dumps(split, indent=1))
    clips.to_parquet(ROOT / "data" / "clips.parquet", index=False)

    print(f"clips={len(clips)} words={clips.word.nunique()} signers={clips.signer.nunique()} "
          f"videos={clips.video.nunique()}")
    print("split:", {k: v for k, v in split.items()})
    per_word = Counter(clips.word)
    print(f"clips/word min={min(per_word.values())} max={max(per_word.values())}")


if __name__ == "__main__":
    main()
