import threading
import time

import numpy as np

from captions.asr import Transcript
from captions.pipeline import Pipeline
from captions.segment import Segment
from captions.voices import Voice

ONE = np.ones(16000, np.float32)


class Segmenter:
    def feed(self, item):
        return item


class Voices:
    def split(self, audio, learn=True):
        return [Voice(0, audio), Voice(1, audio * 2)] if audio[0] == 2 else [Voice(0, audio)]


class Transcriber:
    texts = {1: "你好", 2: "我先走了", 4: "等一下"}

    def __init__(self, delay=0.0):
        self.delay = delay

    def transcribe(self, audio, draft=None):
        time.sleep(self.delay)
        if audio[0] == 9:
            raise RuntimeError("bad sentence")
        return Transcript(self.texts.get(int(audio[0]), ""), (1,))


class Translator:
    def translate(self, zh):
        if zh == "等一下":
            raise RuntimeError("translator is down")
        return zh.upper() + "!"


def run(segments, delay=0.0):
    got, done = [], threading.Event()
    pipeline = Pipeline(Segmenter(), Voices(), Transcriber(delay), Translator(), got.append)
    pipeline.feed(segments)
    time.sleep(0.3 + delay * 6)
    pipeline.close()
    return got


def test_overlapping_voices_become_two_lines():
    [caption] = run([Segment(1, ONE * 2, True)])
    assert [(line.lane, line.zh) for line in caption.lines] == [(0, "我先走了"), (1, "等一下")]


def test_chinese_is_shown_when_translation_fails():
    [caption] = run([Segment(1, ONE * 2, True)])
    assert caption.lines[0].en == "我先走了!" and caption.lines[1].en == ""


def test_a_bad_sentence_does_not_stop_the_next():
    assert [c.id for c in run([Segment(1, ONE * 9, True), Segment(2, ONE, True)])] == [2]


def test_old_drafts_are_dropped_but_finals_never_are():
    busy = [Segment(1, ONE, False)] * 6 + [Segment(1, ONE, True), Segment(2, ONE, True), Segment(3, ONE, True)]
    got = run(busy, delay=0.05)
    assert [c.id for c in got if c.final] == [1, 2, 3]
    assert sum(not c.final for c in got) <= 1
