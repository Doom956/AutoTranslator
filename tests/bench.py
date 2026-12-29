"""Plays Mandarin quietly from another process and times the captions, start to finish.

Run: python tests/bench.py [one|two]    (one speaker at a time, or two at once)
"""
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parent)]
from captions import offline
from captions.app import load_pipeline
from captions.capture import RATE, Capture
from captions.paths import HOME
from speech import clips, error_rate, mix

offline.enforce()
kind = sys.argv[1] if len(sys.argv) > 1 else "one"
found = [c for c in clips() if 3 * RATE < len(c[0]) < 7 * RATE]
men, women = ([c for c in found if c[2] == g] for g in ("MALE", "FEMALE"))
if kind == "one":
    turns = [(a, [zh]) for pair in zip(men[:4], women[:4]) for a, zh, _ in pair]
else:
    turns = [(mix(a, b, int(len(a) * late)), [za, zb])
             for (a, za, _), (b, zb, _), late in zip(men[4:], women[4:], (0, 0.3, 0.6, 0, 0.3))]
timeline, ends, at = [], [], 0
for audio, _ in turns:
    timeline += [audio, np.zeros(int(1.4 * RATE), np.float32)]
    ends.append((at + len(audio)) / RATE)
    at += len(audio) + int(1.4 * RATE)
sound = HOME / "tmp" / f"bench-{kind}.wav"
soundfile.write(sound, np.concatenate([np.full(RATE // 100, 0.001), *timeline]) * 0.1, RATE, subtype="PCM_16")

captions, began, remote = [], [], set()
started = time.time()
pipeline, translator = load_pipeline(lambda c: captions.append((time.monotonic(), c)))
print(f"models ready in {time.time() - started:.0f} s", flush=True)
player = subprocess.Popen([sys.executable, "-c",
                           f"import winsound,sys; sys.stdin.read(1); winsound.PlaySound(r'{sound}', winsound.SND_FILENAME)"],
                          stdin=subprocess.PIPE)


def hear(audio):
    if not began and np.abs(audio).max() > 0:
        began.append(time.monotonic() - (len(audio) - int(np.argmax(np.abs(audio) > 0))) / RATE)
    pipeline.feed(audio)


capture = Capture(player.pid, hear)
capture.start()
player.stdin.write(b"x")
player.stdin.close()
while player.poll() is None:
    for process in [psutil.Process(), *psutil.Process().children(recursive=True)]:
        try:
            remote |= {c.raddr.ip for c in process.net_connections() if c.raddr}
        except psutil.Error:
            pass
    time.sleep(0.5)
time.sleep(4)
capture.stop()
pipeline.close()
translator.close()

waits, errors, split, drafts = [], [], 0, []
for i, ((_, truth), end) in enumerate(zip(turns, ends)):
    start = ends[i - 1] + 0.7 if i else -1
    mine = [(t - began[0], c) for t, c in captions if start < c.heard - began[0] < end + 1.35]
    finals = [(t, c) for t, c in mine if c.final and c.lines]
    lines = [line for _, c in finals for line in c.lines]
    if not finals:
        print(f"{i}: NO CAPTION for {truth}")
        errors.append(1.0)
        continue
    waits.append(finals[-1][0] - end)
    first = [t for t, c in mine if not c.final]
    drafts += [first[0] - start - 0.7] if first else []
    lanes = {}
    for line in lines:
        lanes[line.lane] = lanes.get(line.lane, "") + line.zh
    score = np.mean([min(error_rate(zh, t) for zh in lanes.values()) for t in truth])
    errors.append(score)
    split += len(lanes) == len(truth)
    print(f"{i}: {waits[-1]:.1f} s after the end, {score:.0%} of characters wrong, voices {len(lanes)}/{len(truth)}")
    for line in lines:
        print(f"     [{line.lane}] {line.zh}\n         {line.en}")
print(f"\n{kind}: delay average {np.mean(waits):.2f} s, worst {max(waits):.2f} s | characters wrong {np.mean(errors):.0%} "
      f"| right number of voices {split}/{len(turns)} | first draft after {np.median(drafts):.1f} s")
print("connections outside this PC:", sorted(ip for ip in remote if not ip.startswith("127.") and ip != "::1") or "none")
threading.Timer(3, lambda: __import__("os")._exit(0)).start()
