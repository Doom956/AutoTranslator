# AutoTranslator (Call Captions)

Live English captions for voice calls in Mandarin, or a mix of Mandarin and English, running entirely on a Windows PC.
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
Real Mandarin recordings (Google FLEURS), fed to the app at normal speed:

| | One person at a time | Group call | Two people at once |
|---|---|---|---|
| First English after someone starts talking | 0.7 s | 1.4 s | 1.1 s |
| Whole sentence in English after they stop | 0.2 s | 0.4 s | 0.9 s |
| Marked as final after they stop | 0.7 s | 2.3 s | 2.0 s |
| Characters heard wrong | 1% | 8% | 7% |

All times are averages. The group call has four voices at different volumes, short gaps,
interruptions, brief sounds from others and light noise. It is put together from recordings, and the
fourth voice is a slowed-down copy of the first. The figures are the average of two runs.

"First English" waits for the first five characters to be heard correctly, and saying those
takes most of a second. "Final" is late in a group call when the next person starts at once,
because both are finished together.

### Mixing Mandarin and English
English sentences are shown exactly as spoken, and mixed sentences are translated. Tested on real
Mandarin-English conversation (ASCEND), which is much harder than read-aloud speech:

| | Mixed sentences | English only | Mandarin only |
|---|---|---|---|
| Characters heard wrong, typical clip | 1% | 5% | 0% |
| Characters heard wrong, average | 12% | 11% | 9% |

That is 95 short clips. The average is far above the typical clip because a few go badly wrong. In mixed
sentences 77% of the English words came through; names, jargon and accented words are often missed. In a
separate run of ten clips at normal speed, captions were final 0.8 s after the speaker stopped.

The first table uses small tests with clear, read-aloud speech. Expect more mistakes with slang,
strong accents, bad microphones and loud background noise.

## Limits
- Three or more people talking at the same moment will blur together.
- Voices are numbered, not named, and a number can sometimes change.
- It does not translate your replies into Chinese.
- An app muted in the Windows volume mixer is silent to the captions too. Turn down your
  headphones instead.
- Heavy games compete for the graphics card and can slow captions down.

## How it works
Windows per-app sound capture → sentence detection (Silero VAD) → overlapping voices
separated (SepFormer) and matched (ECAPA) → text as spoken (Qwen3-ASR 0.6B) → English
(Hy-MT2 1.8B in llama.cpp, reachable only from this PC).

- [Design](call-captions-design.md), [Build plan](docs/superpowers/plans/2026-12-28-call-captions.md), [Mockup](mockup.html)
- The models and Python environment are not in this repo. They live in `D:\CallCaptions`,
  or wherever `CALLCAPTIONS_HOME` points. `requirements.txt` lists exact package versions.
- Tests: `python -m pytest tests` and `python tests/bench.py one`, `two`, `call` or `mixed`.
  They need the FLEURS recordings in `testdata`, and the ASCEND ones in `testdata/ascend` for mixed speech.
