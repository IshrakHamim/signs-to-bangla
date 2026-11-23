# Morning report — Signs to Bangla v1.0 (2026-11-24)

## What works
- Live BdSL signing in the browser works end to end. The steps are MediaPipe landmarks, then the Transformer word, then 4 LLM sentences, then a finger-count choice, then MMS-TTS speech.
- Speed: a word in ~1–4 ms server-side after the hands drop. Cached sentences in <3 ms, uncached ~1 s. Speech starts ~0.5 s after the choice.
- Sentence cache: 3,592 of 3,600 single words and ordered pairs are cached (gemma3 4B, 44 min job).
- No silent failures. If the LLM is down, fallback sentences appear with a notice. If TTS is down, a text-only banner appears. Every state has a timeout, a reset gesture and a keyboard path.

## Start it
```bash
open -a Docker                  # Docker Model Runner must be on (Settings > AI)
cd "SICIP Final Project/signs-to-bangla-kit"
make up                         # builds and starts web/api/tts/mlflow (first build takes a few minutes)
open http://localhost:8080      # allow the camera; or press Demo
make down
```

## Test results (final run)
- `make test`: 55 passed, 1 skipped. The skip is the browser e2e inside the plain pytest run, because the stack was not up then.
- `make simulate` (compose :8080): বাবা + চা → 4 options (cache) → spoke "বাবা চা খাবে।". OK.
- `make e2e` (Playwright, fake camera + Demo → speak, 0 console errors): 1 passed.

## Accuracy
Held-out signers U4 + U8: **86.4 % top-1 / 95.1 % top-5** (val U1 + U2 82.2 %). The demo model is retrained on all 18 signers.

## Not working or simplified
- Only 60 words, mostly nouns, so the LLM guesses verbs. Some cached sentences are awkward or don't make sense (e.g. দেনাদার + আলু).
- gemma3 4B returns non-Bangla script ~1–5 % of the time. Those 8 pairs stay uncached, and live calls fall back to template sentences.
- Three or more words are never precomputed. They always need a live LLM call (~1 s).
- Live accuracy for a new signer (you) will be below the held-out number, mainly in poor light or with hands partly out of frame.
- The finger counter uses the most visible hand. Thumb detection is the weakest part with a side-on palm.

## First 3 things to try live
1. Press **Demo** first to confirm the whole chain and the audio work. Click the page once if the browser blocks sound.
2. Sign বাবা, lower your hands, sign চা, then rest for 2 s. Hold up 2 fingers steadily until the ring fills.
3. Try an open palm (new options) and a fist (reset). Then sign a word you know well under different lighting and watch the confidence badge.
