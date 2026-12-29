"""Connects the stages: sound in, captions out."""
import logging
import queue
import re
import threading
import time
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from .asr import Transcript
from .segment import Segment

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Line:
    lane: int
    zh: str
    en: str = ""


@dataclass(frozen=True)
class Caption:
    """Everything said in one stretch of speech. Each one replaces the earlier one with the same id."""
    id: int
    final: bool
    lines: tuple[Line, ...]
    heard: float = 0.0  # when the sound arrived, to measure delay


def _same(a: str, b: str) -> bool:
    a, b = (re.sub(r"\W", "", t) for t in (a, b))
    return bool(a and b) and (a in b or b in a)


class _Inbox:
    """Finals wait their turn. Only the newest draft is kept, and finals go first."""

    def __init__(self):
        self._finals, self._draft = queue.SimpleQueue(), None
        self._lock, self._any = threading.Lock(), threading.Semaphore(0)

    def put(self, item) -> None:
        with self._lock:
            if item is None or item[0].final:
                self._finals.put(item)
                if item and self._draft and self._draft[0].id <= item[0].id:
                    self._draft = None
            else:
                self._draft = item
        self._any.release()

    def get(self):
        while True:
            self._any.acquire()
            with self._lock:
                if not self._finals.empty():
                    return self._finals.get()
                if self._draft:
                    item, self._draft = self._draft, None
                    return item


class Pipeline:
    def __init__(self, segmenter, voices, transcriber, translator, on_caption: Callable[[Caption], None]):
        self._segmenter, self._voices = segmenter, voices
        self._transcriber, self._translator, self._on_caption = transcriber, translator, on_caption
        self._sound = queue.SimpleQueue()
        self._speech, self._text = _Inbox(), _Inbox()
        self._drafts: tuple[int, dict[int, Transcript]] = (0, {})
        self._threads = [threading.Thread(target=self._loop, args=(source, work), name=name, daemon=True)
                         for source, work, name in ((self._sound, self._listen, "listen"),
                                                    (self._speech, self._recognise, "recognise"),
                                                    (self._text, self._translate, "translate"))]
        for thread in self._threads:
            thread.start()

    def feed(self, audio: np.ndarray) -> None:
        self._sound.put((audio, time.monotonic()))

    def close(self) -> None:
        for source in (self._sound, self._speech, self._text):
            source.put(None)
        for thread in self._threads:
            thread.join(5)

    @staticmethod
    def _loop(source, work) -> None:
        while (item := source.get()) is not None:
            try:
                work(*item)
            except Exception:  # one bad sentence must not end the captions
                log.exception("Skipped a piece of speech")

    def _listen(self, audio: np.ndarray, heard: float) -> None:
        for segment in self._segmenter.feed(audio):
            self._speech.put((segment, heard))

    def _recognise(self, segment: Segment, heard: float) -> None:
        known = self._drafts[1] if self._drafts[0] == segment.id else {}
        voices = self._voices.split(segment.audio, learn=segment.final)
        single = next(iter(known.values())) if len(known) == 1 else None
        said = [(v.lane, self._transcriber.transcribe(v.audio, known.get(v.lane, single))) for v in voices]
        if len(said) == 2 and _same(said[0][1].text, said[1][1].text):  # one voice after all
            lane = voices[int(np.argmax([(v.audio ** 2).mean() for v in voices]))].lane
            said = [(lane, self._transcriber.transcribe(segment.audio, known.get(lane, single)))]
        self._drafts = (segment.id, dict(said))
        lines = tuple(Line(lane, t.text) for lane, t in said if re.search(r"\w", t.text))
        if lines or segment.final:
            self._text.put((Caption(segment.id, segment.final, lines, heard),))

    def _translate(self, caption: Caption) -> None:
        lines = []
        for line in caption.lines:
            try:
                lines.append(replace(line, en=self._translator.translate(line.zh)))
            except Exception:
                log.exception("Could not translate, showing the Chinese only")
                lines.append(line)
        self._on_caption(replace(caption, lines=tuple(lines)))
