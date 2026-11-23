"""Run each candidate LLM on a few word combinations and print sentences + latency (M5 model pick)."""
from __future__ import annotations

import asyncio
import sys
import time

from signs.config import load_config

from api.app.llm import LLMClient, LLMError

COMBOS = [["বাবা", "চা"], ["মা", "আম"], ["ডাক্তার", "চোখ ওঠা"], ["ভাই", "জুতা"], ["দাদী", "দুর্বল", "চিকিৎসা"]]


async def main(models: list[str]) -> None:
    cfg = load_config()["llm"]
    for model in models:
        llm = LLMClient(cfg, model=model)
        for words in COMBOS:
            t0 = time.perf_counter()
            try:
                out = await llm.sentences(words, cfg["temperature"])
            except LLMError as e:
                out = [f"ERROR {e}"]
            print(f"{model} | {' + '.join(words)} | {time.perf_counter() - t0:.2f}s")
            for s in out:
                print("   ", s)
        await llm.aclose()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or ["ai/qwen3:8B-Q4_K_M", "ai/gemma3:4B-Q4_K_M"]))
