# Call Captions Implementation Plan

> **For agentic workers:** use superpowers:executing-plans to implement this plan task by task.

**Goal:** A floating window that shows live English captions for Mandarin calls, fully on this PC.

**Architecture:** One capture thread feeds 16 kHz mono audio to a segmenter. A worker
turns each utterance into one or more voices, transcribes each, and translates it through
a local llama.cpp server. Results reach the Qt window as `Caption` events.

**Tech stack:** Python 3.13, PyTorch cu128, transformers, speechbrain, silero-vad, PySide6, llama.cpp (Vulkan).

**Spec:** [call-captions-design.md](../../../call-captions-design.md)

## Global constraints
- Everything installed, cached or temporary goes under `D:\CallCaptions`, never C:.
- No network connections except to 127.0.0.1 once set up.
- No microphone use. Audio never touches the disk.
- `.ckpt` files load with `weights_only=True`.
- Target: final caption within about 2 seconds of a sentence ending.
- The window never takes keyboard focus from the call.

## Review focus
- The chosen app closes or plays nothing: keep waiting, say so, recover by itself.
- Someone talks for a minute without a pause: split at 12 s, lose nothing.
- Music, silence or noise: no invented captions.
- One person speaking: never shown as two voices.
- The translator process dies: show the Chinese, restart it, do not freeze.

## Files
| File | Responsibility |
|---|---|
| `captions/capture.py` | List apps playing sound; capture one app or everything |
| `captions/segment.py` | Split audio into utterances |
| `captions/voices.py` | Separate overlaps, match voices to lanes |
| `captions/asr.py` | Mandarin audio to Chinese text |
| `captions/translate.py` | Run llama-server; Chinese to English |
| `captions/pipeline.py` | Connect the stages, emit `Caption` |
| `captions/offline.py` | Block non-local network use |
| `captions/window.py`, `captions/app.py` | Window, tray, hotkey, startup |
| `tests/` | Unit tests; `tests/bench.py` for speed and overlap |

## Tasks (each: failing test, implement, pass, commit)
1. **Offline guard.** `offline.enforce() -> None`. Test: connecting to 127.0.0.1 works, any other address raises `OfflineError`.
2. **Capture.** `list_apps() -> list[App(pid, name)]`; `Capture(pid: int | None, on_audio: Callable[[np.ndarray], None])` with `start()`/`stop()`. `None` means everything except this app. Test: a tone played by a child process is heard with its pid, and is not heard under another pid.
3. **Segmenter.** `Segmenter.feed(audio) -> list[Segment(id, audio, final)]`. Tests: silence gives nothing; speech then 0.5 s of quiet gives one final; 30 s of speech gives finals of at most 12 s with no samples lost.
4. **Speech to text.** `Transcriber.transcribe(list[np.ndarray]) -> list[str]`. Test: a Mandarin clip matches its transcript.
5. **Translation.** `Translator.translate(zh, context) -> str`, `close()`. Tests: a known sentence; server killed, then the next call succeeds.
6. **Voices.** `Voices.split(audio) -> list[Voice(lane, audio)]`. Tests: one speaker gives one voice; a two-speaker mix gives two; the same person keeps their lane.
7. **Pipeline.** `Pipeline(on_caption)`, `Caption(id, lane, zh, en, final)`. Drafts are dropped when work backs up; finals never are.
8. **Window.** Matches the mockup, one line per voice. Tests: `WindowDoesNotAcceptFocus` is set; two lanes show together.
9. **Prove it.** Benchmark speed and overlap on Mandarin speech; run with the internet blocked; shortcut; push.
