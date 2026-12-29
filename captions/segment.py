"""Finds where each spoken sentence starts and ends."""
from dataclasses import dataclass

import numpy as np
import torch
from silero_vad import load_silero_vad

from .capture import RATE

FRAME = 512  # 32 ms, the size the speech detector expects
PAUSE = 0.16  # seconds of quiet after which the sentence is worth finishing early
START, STOP = 0.5, 0.35  # speech probability that opens and keeps open a segment


@dataclass(frozen=True)
class Segment:
    id: int
    audio: np.ndarray
    final: bool
    spoken: int = 0  # samples up to the last word, the same in a draft and final if nobody spoke in between
    paused: bool = False  # the speaker has just gone quiet, so this draft is probably complete


class Segmenter:
    def __init__(self, quiet: float = 0.3, longest: float = 12.0, draft_every: float = 0.35,
                 shortest: float = 0.25, lead: float = 0.3):
        self._vad = load_silero_vad(onnx=False)
        self._quiet, self._longest = int(quiet * RATE), int(longest * RATE)
        self._draft_every, self._shortest, self._lead = int(draft_every * RATE), int(shortest * RATE), int(lead * RATE)
        self._rest = np.zeros(0, np.float32)
        self._recent = np.zeros(0, np.float32)  # sound just before speech, so first syllables are kept
        self._id = 0
        self._asked: tuple[int, int] | None = None
        self._clear()

    def _clear(self) -> None:
        self._frames, self._scores = [], []
        self._length = self._spoken = self._silent = self._drafted = 0

    def cut(self, id: int, at: int) -> None:
        """Ends segment `id` at sample `at`, because someone else took over. Safe from any thread."""
        self._asked = (id, at)

    def feed(self, audio: np.ndarray) -> list[Segment]:
        self._rest = np.concatenate([self._rest, audio])
        found = []
        while len(self._rest) >= FRAME:
            frame, self._rest = self._rest[:FRAME], self._rest[FRAME:]
            with torch.inference_mode():
                score = self._vad(torch.from_numpy(frame.copy()), RATE).item()
            found += self._step(frame, score)
        return found

    def _step(self, frame: np.ndarray, score: float) -> list[Segment]:
        if not self._frames:
            if score < START:
                self._recent = np.concatenate([self._recent, frame])[-self._lead:]
                return []
            self._id += 1
            self._add(self._recent, 0.0)
            self._drafted = self._length  # the first draft waits for speech, not for the lead-in
            self._recent = np.zeros(0, np.float32)
        self._add(frame, score)
        self._spoken += FRAME * (score >= STOP)
        self._silent = 0 if score >= STOP else self._silent + FRAME
        if self._silent >= self._quiet:
            done = [Segment(self._id, self._audio(), True, self._length - self._silent)] if self._spoken >= self._shortest else []
            self._clear()
            self._vad.reset_states()
            return done
        asked, self._asked = self._asked, None
        if asked and asked[0] == self._id and 0 < asked[1] < self._length:
            ends = np.cumsum([len(f) for f in self._frames])
            return [self._split(int(np.searchsorted(ends, asked[1])) + 1)]
        if self._length >= self._longest:  # no pause at all, so cut at the quietest moment of the last third
            first = len(self._scores) * 2 // 3
            return [self._split(first + int(np.argmin(self._scores[first:])) + 1)]
        if self._spoken < self._shortest:
            return []
        paused = 0 <= self._silent - int(PAUSE * RATE) < FRAME
        if paused or (not self._silent and self._length - self._drafted >= self._draft_every):
            self._drafted = self._length
            return [Segment(self._id, self._audio(), False, self._length - self._silent, paused)]
        return []

    def _add(self, frame: np.ndarray, score: float) -> None:
        if len(frame):
            self._frames.append(frame)
            self._scores.append(score)
            self._length += len(frame)

    def _audio(self) -> np.ndarray:
        return np.concatenate(self._frames)

    def _split(self, cut: int) -> Segment:
        """Ends the segment after `cut` frames. The rest starts a new one."""
        done = Segment(self._id, np.concatenate(self._frames[:cut]), True, sum(map(len, self._frames[:cut])))
        frames, scores = self._frames[cut:], self._scores[cut:]
        self._clear()
        self._id += 1
        for frame, score in zip(frames, scores):
            self._add(frame, score)
            self._spoken += FRAME * (score >= STOP)
        return done
