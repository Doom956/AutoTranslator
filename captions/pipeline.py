"""Connects the stages: sound in, captions out."""
from __future__ import annotations

import logging
import queue
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import TYPE_CHECKING, Callable

import numpy as np

if TYPE_CHECKING:  # these load the AI libraries, and the window should not wait for that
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
    """Nearly the same words on both tracks means it was one person."""
    a, b = (re.sub(r"\W", "", t) for t in (a, b))
    return bool(a and b) and (a in b or b in a or SequenceMatcher(None, a, b).ratio() > 0.7)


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

    def urgent(self) -> bool:
        """True when a finished sentence is waiting."""
        with self._lock:
            return not self._finals.empty() or bool(self._draft and self._draft[0].paused)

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
        self._rest_until = 0.0
        self._finished = (0, 0)  # segment and length of the last pause draft, which a final can reuse
        self._translated: OrderedDict[str, str] = OrderedDict()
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
        if segment.final and self._finished == (segment.id, segment.spoken):
            return self._send(segment, known, heard)
        started = time.monotonic()
        live = not (segment.final or segment.paused)  # someone is still talking
        if live and started < self._rest_until:
            return
        voices = self._voices.split(segment.audio, learn=segment.final or segment.paused)
        single = next(iter(known.values())) if len(known) == 1 else None
        said = []
        for voice in voices:
            if live and self._speech.urgent():
                return  # this draft is already out of date
            said.append((voice.lane, self._transcriber.transcribe(voice.audio, known.get(voice.lane, single))))
        if len(said) == 2 and _same(said[0][1].text, said[1][1].text):  # one voice after all
            lane = voices[int(np.argmax([(v.audio ** 2).mean() for v in voices]))].lane
            said = [(lane, self._transcriber.transcribe(segment.audio, known.get(lane, single)))]
        self._drafts = (segment.id, dict(said))
        self._finished = (segment.id, segment.spoken) if segment.paused else (0, 0)
        now = time.monotonic()
        self._rest_until = now + (now - started) / 2  # leaves the graphics card room for the final
        self._send(segment, self._drafts[1], heard)

    def _send(self, segment: Segment, said: dict[int, Transcript], heard: float) -> None:
        lines = tuple(Line(lane, t.text) for lane, t in said.items() if re.search(r"\w", t.text))
        if lines or segment.final:
            self._text.put((Caption(segment.id, segment.final, lines, heard),))

    def _translate(self, caption: Caption) -> None:
        lines = []
        for line in caption.lines:
            try:
                if line.zh not in self._translated:
                    self._translated[line.zh] = self._translator.translate(line.zh)
                    if len(self._translated) > 50:
                        self._translated.popitem(last=False)
                lines.append(replace(line, en=self._translated[line.zh]))
            except Exception:
                log.exception("Could not translate, showing the Chinese only")
                lines.append(line)
        self._on_caption(replace(caption, lines=tuple(lines)))
