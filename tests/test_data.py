"""M1 checks on the committed metadata (labels.json, split.json)."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):
    path = ROOT / "data" / name
    if not path.exists():
        pytest.skip(f"{name} not built; run scripts/prepare_data.py")
    return json.loads(path.read_text())


def test_labels_complete_and_unique():
    labels = _load("labels.json")
    assert [l["id"] for l in labels] == list(range(60))
    assert len({l["word"] for l in labels}) == 60
    assert len({l["bangla"] for l in labels}) == 60
    for l in labels:
        # every Bangla label contains Bengali-script characters (U+0980..U+09FF)
        assert any("ঀ" <= c <= "৿" for c in l["bangla"]), l


def test_split_disjoint_and_paper_test_signers():
    split = _load("split.json")
    assert split["test"] == ["U4", "U8"]
    assert len(split["val"]) == 2
    sets = [set(split[k]) for k in ("train", "val", "test")]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert len(set().union(*sets)) == 18
    assert sum(split["counts"].values()) == 9307


def test_clip_index_matches_raw():
    pd = pytest.importorskip("pandas")
    path = ROOT / "data" / "clips.parquet"
    if not path.exists():
        pytest.skip("clips.parquet not built")
    clips = pd.read_parquet(path)
    assert len(clips) == 9307 and clips.clip_id.is_unique
    assert (clips.end > clips.start).all()
    assert clips.label.between(0, 59).all()
