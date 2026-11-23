"""Fill the sentence cache for every single word and every ordered word pair (M9 job).

Resumable: keys already in the SQLite cache are skipped. LLM failures (fallback) are not cached,
so a re-run retries them. Prints a progress line every 100 items.

    uv run python scripts/precompute_sentences.py [--limit N] [--concurrency 2]
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from signs.config import load_config  # noqa: E402

from api.app.sentences import SentenceService, cache_key  # noqa: E402


def all_combos(n: int) -> list[tuple[int, ...]]:
    """60 singles first (most used), then all n*(n-1) ordered pairs."""
    return [(i,) for i in range(n)] + list(itertools.permutations(range(n), 2))


async def main(limit: int | None, concurrency: int) -> int:
    cfg = load_config()
    labels = json.loads((ROOT / "models/champion/labels.json").read_text())
    bn = [l["bangla"] for l in labels]
    svc = SentenceService.from_config(cfg, ROOT)
    combos = all_combos(len(bn))
    todo = [c for c in combos if svc.cache.get(cache_key(list(c))) is None]
    if limit is not None:
        todo = todo[:limit]
    print(f"total={len(combos)} cached={len(combos) - len(todo) if limit is None else '?'} todo={len(todo)}",
          flush=True)
    sem = asyncio.Semaphore(concurrency)
    counts = {"llm": 0, "fallback": 0, "cache": 0}
    done, t0 = 0, time.perf_counter()

    async def one(c: tuple[int, ...]) -> None:
        nonlocal done
        async with sem:
            opts = await svc.generate(list(c), [bn[i] for i in c])
        counts[opts.source] += 1
        done += 1
        if done % 100 == 0 or done == len(todo):
            el = time.perf_counter() - t0
            eta = el / done * (len(todo) - done)
            print(f"progress {done}/{len(todo)} llm={counts['llm']} fallback={counts['fallback']} "
                  f"elapsed={el / 60:.1f}m eta={eta / 60:.1f}m", flush=True)

    await svc.warm_up()
    await asyncio.gather(*(one(c) for c in todo))
    await svc.aclose()
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min: {counts}", flush=True)
    return 0 if counts["fallback"] <= max(10, len(todo) // 10) else 1  # >10% failures -> non-zero


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N uncached items (timing)")
    ap.add_argument("--concurrency", type=int, default=2)
    a = ap.parse_args()
    sys.exit(asyncio.run(main(a.limit, a.concurrency)))
