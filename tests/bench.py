"""Feeds Mandarin to the app at normal speed, without playing a sound, and times the captions.

Run: python tests/bench.py one|two|call|mixed
  one   one person at a time
  two   two people at once
  call  a group call: four voices, quick replies, interruptions, "mm-hm" sounds and noise
  mixed real conversation that switches between Mandarin and English
Set CAPTIONS_CODE to a folder to test another copy of the app with the same audio.
"""
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import psutil

HERE = Path(__file__).parent
sys.path[:0] = [os.environ.get("CAPTIONS_CODE", str(HERE.parent)), str(HERE)]
import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from captions import offline
from captions.app import load_pipeline
from captions.capture import RATE
from speech import clips, conversation, part_error

DETECTOR = load_silero_vad(onnx=False)


@dataclass
class Turn:
    who: int
    at: float  # seconds
    audio: np.ndarray
    zh: str  # empty for a sound with no words to check

    @property
    def end(self):
        return self.at + len(self.audio) / RATE


def spoken_part(audio):
    """Drops breath and room noise around the words, so delays count from the real first and last word."""
    parts = get_speech_timestamps(torch.from_numpy(audio), DETECTOR, sampling_rate=RATE, speech_pad_ms=30)
    return audio[parts[0]["start"]:parts[-1]["end"]]


def one_at_a_time(found):
    men, women = ([c for c in found if c[2] == g] for g in ("MALE", "FEMALE"))
    turns, at = [], 0.0
    for pair in zip(men[:4], women[:4]):
        for who, (audio, zh, _) in enumerate(pair):
            turns.append(Turn(who, at, audio, zh))
            at = turns[-1].end + 1.4
    return turns


def two_at_once(found):
    men, women = ([c for c in found if c[2] == g] for g in ("MALE", "FEMALE"))
    turns, at = [], 0.0
    for a, b, late in zip(men[4:], women[4:], (0, 0.3, 0.6, 0, 0.3)):
        first = Turn(0, at, a[0], a[1])
        turns += [first, Turn(1, at + late * len(a[0]) / RATE, b[0], b[1])]
        at = max(t.end for t in turns[-2:]) + 1.4
    return turns


def group_call(voices):
    """`voices` is four lists of clips. Gaps between turns: positive is a pause, negative an interruption."""
    order = [0, 1, 2, 0, 3, 1, 2, 3, 0, 2]
    gaps = [0, 0.25, 0.6, 0.1, -0.8, 0.4, 0.15, -1.2, 0.5, 0.2]
    volume = [1.0, 0.5, 0.8, 0.4]
    turns, at, used = [], 0.0, [0] * 4
    for i, (who, gap) in enumerate(zip(order, gaps)):
        audio, zh = voices[who][used[who]]
        used[who] += 1
        turns.append(Turn(who, max(0.0, at + gap), audio * volume[who], zh))
        at = turns[-1].end
        if i in (1, 3, 6, 8):  # someone else makes a short sound while they talk
            other = (who + 1) % 4
            sound = voices[other][-1][0]
            loud = np.argmax(np.convolve(np.abs(sound), np.ones(RATE // 2), "valid"))
            turns.append(Turn(other, turns[-1].at + 1.2, sound[loud:loud + RATE // 2] * volume[other] * 0.7, ""))
    return turns


def switching_languages():
    pick = {k: [c for c in conversation(k) if 3 * RATE < len(c[0]) < 7 * RATE] for k in ("mixed", "en", "zh")}
    turns, at = [], 0.0
    for i, language in enumerate(("mixed", "en", "mixed", "zh", "mixed", "en", "mixed", "mixed", "en", "mixed")):
        audio, text = pick[language][i * len(pick[language]) // 10]
        turns.append(Turn(0, at, spoken_part(audio), text))
        at = turns[-1].end + 1.0
    return turns


def overlap_words(before, after):
    """How many words already on screen were changed by the next update."""
    a, b = (re.findall(r"[\w']+", t.lower()) for t in (before, after))
    same = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return len(a) - same


def main(kind):
    offline.enforce()
    found = [c for c in clips() if 3 * RATE < len(c[0]) < 7 * RATE]
    if kind == "call":
        from call_voices import four_voices
        turns = group_call([[(spoken_part(a), zh) for a, zh in person] for person in four_voices()])
    elif kind == "mixed":
        turns = switching_languages()
    else:
        turns = {"one": one_at_a_time, "two": two_at_once}[kind]([(spoken_part(a), *rest) for a, *rest in found])
    track = np.zeros(int((max(t.end for t in turns) + 1.4) * RATE), np.float32)
    for turn in turns:
        i = int(turn.at * RATE)
        track[i:i + len(turn.audio)] += turn.audio
    if kind == "call":
        track += np.random.default_rng(0).standard_normal(len(track)).astype(np.float32) * 0.002
    captions, remote, finished = [], set(), threading.Event()
    pipeline, translator = load_pipeline(lambda c: captions.append((time.monotonic(), c)))

    def watch():
        while not finished.wait(0.5):
            for process in [psutil.Process(), *psutil.Process().children(recursive=True)]:
                try:
                    remote.update(c.raddr.ip for c in process.net_connections() if c.raddr)
                except psutil.Error:
                    pass

    threading.Thread(target=watch, daemon=True).start()
    track, step, began = track * 0.1, RATE // 50, time.monotonic()  # 20 ms at a time, like Windows
    for i in range(0, len(track), step):
        time.sleep(max(0.0, began + (i + step) / RATE - time.monotonic()))
        pipeline.feed(track[i:i + step])
    time.sleep(3)
    finished.set()
    pipeline.close()
    translator.close()
    report(kind, turns, [(t - began, c) for t, c in captions])
    print("connections outside this PC:", sorted(i for i in remote if not i.startswith("127.") and i != "::1") or "none")


def report(kind, turns, captions):
    finals = [(t, c) for t, c in captions if c.final]
    said = {}
    for _, caption in finals:
        for line in caption.lines:
            said[line.lane] = said.get(line.lane, "") + line.zh
            print(f"  [{line.lane}] {line.zh}\n      {line.en}")
    first, shown, done, wrong, lanes = [], [], [], [], {}
    for turn in (t for t in turns if t.zh):
        def seen(piece, group, after):
            return next((t for t, c in group if t > after for line in c.lines
                         if line.en and part_error(line.zh, piece) <= 0.4), None)
        scores = {lane: part_error(text, turn.zh) for lane, text in said.items()} or {-1: 1.0}
        lane = min(scores, key=scores.get)
        wrong.append(scores[lane])
        lanes.setdefault(turn.who, []).append(lane)
        start, end = turn.zh[:5], turn.zh.rstrip("。!?!?")[-5:]
        print(f"  {turn.at:5.1f} s, person {turn.who}: {scores[lane]:.0%} wrong,"
              + "".join(f" {name} {'-' if (w := seen(piece, group, after)) is None else f'{w - origin:.1f}'}"
                        for name, piece, group, after, origin in (
                            ("first", start, captions, turn.at, turn.at), ("whole", end, captions, turn.end - 0.5, turn.end),
                            ("final", end, finals, turn.end - 0.5, turn.end))))
        for times, when, origin in ((first, seen(start, captions, turn.at), turn.at),
                                    (shown, seen(end, captions, turn.end - 0.5), turn.end),
                                    (done, seen(end, finals, turn.end - 0.5), turn.end)):
            if when is not None:
                times.append(when - origin)
    home = {who: max(set(found), key=found.count) for who, found in lanes.items()}
    steady = sum(lane == home[who] for who, found in lanes.items() for lane in found)
    total = sum(map(len, lanes.values()))
    changed, last = [], {}
    for _, caption in captions:
        for line in caption.lines:
            key = caption.id, line.lane
            if last.get(key):
                changed.append(overlap_words(last[key], line.en))
            last[key] = line.en
    def spread(times):
        return f"{np.mean(times):.2f} s average, {max(times):.2f} worst ({len(times)}/{total})" if times else "never"
    print(f"\n{kind.upper()}: first English after {spread(first)}\n  whole sentence on screen after {spread(shown)}"
          f"\n  marked final after {spread(done)}\n  characters wrong {np.mean(wrong):.0%} (each: "
          f"{' '.join(f'{w:.0%}' for w in wrong)})\n  same voice kept {steady}/{total}, voices used "
          f"{len(set(home.values()))} for {len(home)} people, {len(said)} shown\n  final captions {len(finals)}"
          f", words rewritten per update {np.mean(changed or [0]):.1f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "one")
    threading.Timer(3, lambda: os._exit(0)).start()
