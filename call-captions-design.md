# Call Captions: short design

## What it's for
Understand Mandarin voice calls as they happen, through live English captions.
You asked for it to be safe, to run without outside services, to be there
whenever you want it, and to be fast.

## Goals
- Works with any app that plays sound on this PC.
- Runs offline after setup. No account, subscription or cloud service.
- Opens from a desktop shortcut or a hotkey.
- Target: final English within about 2 seconds of a sentence ending, with a
  draft while the person is still talking. This will be measured, not assumed.

## Not in this version
- Translating your replies into Chinese.
- Labelling who is speaking.
- Dialects other than Mandarin.

## What would make it a failure
- Call audio or text leaving the PC.
- Captions so late that the conversation has moved on.
- The window covering the call or taking keyboard focus from it.

## Approaches
- A. Two local models, speech to Chinese text, then Chinese to English.
  Private and shows both languages, but the largest download. **Chosen**: it
  fits "safe, not external, fast".
- B. One local Whisper model straight to English. Simpler, but no Chinese text
  to check against, and weaker translations expected.
- C. Cloud service. Ruled out, because calls would leave the PC.

## How it works
1. Capture sound from one chosen app, or from everything you hear.
2. Detect when someone is speaking, and where sentences end.
3. Qwen3-ASR 0.6B turns the Mandarin into Chinese text on the graphics card.
4. Hy-MT2 1.8B translates it into English on the graphics card.
5. The floating window shows a lighter draft, then the final caption.

## Safety
- After setup, the app is set to offline mode and makes no internet connections.
  The two parts talk to each other inside this PC only.
- Audio is held in memory and discarded. Captions are saved only if you press save.
- It only listens to sound output. It does not use the microphone.
- The part that hears the calls is written for this app using Microsoft's
  documented Windows audio feature, not a little-known third-party package.
- Models come from their makers' own Hugging Face pages, in file formats that
  hold data rather than runnable code. Checksums are verified.
- Software versions are pinned, so nothing updates by itself.
- No administrator rights, and no changes to Windows security settings.

## Speed
- Models load once and stay ready while the app is open.
- Closing the window hides it to the tray. Quitting frees the graphics memory.
- A graphics-heavy game running at the same time may slow it down.

## Downloads (all to D:\CallCaptions)
| What | From | Size |
|---|---|---|
| Qwen3-ASR 0.6B | huggingface.co/Qwen | 1.88 GB |
| Hy-MT2 1.8B (Q8) | huggingface.co/tencent | 1.91 GB |
| PyTorch, PySide6 and supporting Python packages | pytorch.org, pypi.org | about 4 GB (estimate) |
| llama.cpp for Windows | github.com/ggml-org | under 1 GB (estimate) |

Removing it means deleting that folder and the desktop shortcut.

## Look
As in the mockup: celadon-green strip, newest line large, older lines smaller,
Chinese above English. Controls for app, text size, Chinese on/off and pause.

## Left to the builder
Audio chunk sizes, silence thresholds, how often drafts refresh, and the hotkey.
