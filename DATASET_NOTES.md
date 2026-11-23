# BdSLW60 dataset notes (M1)

## Structure
- `data/raw/W<a>-<b>/` — 30 folders, each holding 2 words (e.g. `W1-2` = W1, W2). Word ids are non-contiguous (W1–W12, W19–20, W37–50, W91–100, W111–112, W211–220, W351–360); class order follows `BdSLW60.pdf`.
- Per folder: long videos `U<signer>W<word>F.mp4` (one per signer × word, front view, several repetitions each), `annotationW<a>-<b>.txt` (raw human notes) and `output1.json` (parsed annotations).
- `output1.json`: `word → signer → LeftHand|RightHand → file → {FrameRate, no_of_trials, trials{i: {starting, ending}}}`. **Clips are not pre-cut**: each trial is a frame range inside a long video. We use `output1.json` as ground truth (the `.txt` has start/end *ranges*; the JSON has the tight sign interval).
- Index built by `scripts/prepare_data.py` → `data/clips.parquet` (clip_id, word, label, signer, orientation, video, fps_annotated, start, end).

## Counts (real)
- **Clips 9,307 · words 60 · signers 18** — matches the paper exactly (9,307 / 60 / 18).
- Videos: 777 mp4, 773 annotated. Unannotated (ignored): U13W351F, U14W351F (W351-352), U6W43F (W43-44), U2W50F (W49-50).
- Orientation entries: 653 RightHand, 130 LeftHand (left-handed signers / segments).
- Clips per word: min 113 (W111) … max 219 (W359); words W91–W220 have ~118–145, W351–360 ~171–219.
- Clips per signer: U1 975, U2 744, U3 583, U4 637, U5 600, U6 815, U7 107, U8 639, U9 656, U10 383, U11 771, U12 655, U13 621, U14 112, U15 655, U16 97, U17 116, U18 141.
- U7, U14, U16, U17, U18 cover only 9–10 words; U10 covers 28 words. All others cover all 60.
- Sign length (end − start): median 31 frames, mean 35, min 5, max 163.

## Frame rates and resolution
- Annotated FrameRate: 24 (354 entries), 30 (290), 15 (139). Container fps mostly matches; 26 videos report slightly different fps (23, 29, 16–28) — annotations are frame indices, so use frame indices, not timestamps.
- Resolution: 1280×720 (484), 960×720 (246), 1920×1080 (35), 640×480 (18).
- No trial ends past the video's frame count; no empty/inverted intervals.

## Oddities
- 9 videos are listed twice in `output1.json`, under both LeftHand and RightHand with *different* trials (signer switched hands mid-video); both sets are kept (clip_id suffix L/R + trial index keeps them unique).
- `no_of_trials` disagrees with the actual trial list in 134 entries (values like `""`, `"*/"`, off-by-one) — we count the trial list itself.

## Split (`data/split.json`)
- Test: U4, U8 (paper). Val: U1, U2 (random.Random(42).sample of full signers with ≥500 clips). Train: the other 14.
- Clips: train 6,312 · val 1,719 · test 1,276.
