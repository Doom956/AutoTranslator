# AutoTranslator (Call Captions)

Live English captions for Mandarin voice calls, running entirely on a Windows PC.
Nothing you hear is sent anywhere or saved, unless you press Save.

## Using it
1. Open **Call Captions** from the desktop. The window shows at once, and captions
   are ready about 20 seconds later.
2. Under **Listening to**, pick the app your call is in. One app alone is much more
   accurate than **Everything I hear**, which mixes in videos, music and games.
3. Talk as normal. Lighter text is a draft, and solid text is final.

**Ctrl+Alt+C** shows or hides the window while the app is running. ✕ hides it to the tray,
where it stays ready. To free the graphics memory, right-click the tray icon and choose Quit.

## Measured on an RTX 2070 Super
Real Mandarin recordings (Google FLEURS), played through Windows and captured by the app:

| | One person at a time | Two people at once |
|---|---|---|
| Final caption after the sentence ends | 1.1 s average, 1.8 s worst | 2.6 s average, 3.7 s worst |
| Characters heard wrong | 2% | 12% |
| Right number of voices | 8 of 8 | 5 of 5 |

These are small tests with clear, read-aloud speech. Expect more mistakes with slang,
strong accents, bad microphones and loud background noise.

## Limits
- Three or more people talking at the same moment will blur together.
- Voices are numbered, not named, and a number can sometimes change.
- It does not translate your replies into Chinese.
- Heavy games compete for the graphics card and can slow captions down.

## How it works
Windows per-app sound capture → sentence detection (Silero VAD) → overlapping voices
separated (SepFormer) and matched (ECAPA) → Chinese text (Qwen3-ASR 0.6B) → English
(Hy-MT2 1.8B in llama.cpp, reachable only from this PC).

- [Design](call-captions-design.md), [Build plan](docs/superpowers/plans/2026-12-28-call-captions.md), [Mockup](mockup.html)
- The models and Python environment are not in this repo. They live in `D:\CallCaptions`,
  or wherever `CALLCAPTIONS_HOME` points. `requirements.txt` lists exact package versions.
- Tests: `python -m pytest tests` and `python tests/bench.py one` or `two`. The model
  tests and benchmarks need the FLEURS recordings in `testdata`.
