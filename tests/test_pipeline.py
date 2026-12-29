import threading
import time

import numpy as np

from captions.asr import Transcript
from captions.pipeline import Caption, Line, Pipeline, _same
from captions.segment import Segment
from captions.lanes import Second, Voice

ONE = np.ones(16000, np.float32)


class Segmenter:
    asked = None

    def feed(self, item):
        return item

    def cut(self, id, at):
        self.asked = (id, at)


class Voices:
    def split(self, audio, learn=True):
        return [Voice(0, audio), Voice(1, audio * 2)] if audio[0] == 2 else [Voice(0, audio)]

    def second(self, audio):
        return {2: Second(None), 3: Second(8000)}.get(int(audio[0]))

    def alone(self, audio):
        return Voice(0, audio)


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
    def translate(self, zh, start=""):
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


def test_final_reuses_the_draft_made_when_the_speaker_paused():
    calls = []

    class Counting(Transcriber):
        def transcribe(self, audio, draft=None):
            calls.append(1)
            return super().transcribe(audio, draft)

    got = []
    pipeline = Pipeline(Segmenter(), Voices(), Counting(), Translator(), got.append)
    pipeline.feed([Segment(1, ONE, False, 16000, True)])
    time.sleep(0.2)
    pipeline.feed([Segment(1, ONE, True, 16000)])
    time.sleep(0.2)
    pipeline.feed([Segment(2, ONE, False, 16000, True)])
    time.sleep(0.2)
    pipeline.feed([Segment(2, ONE, True, 20000)])  # they carried on talking
    time.sleep(0.2)
    pipeline.close()
    assert len(calls) == 3
    assert [(c.id, c.final, c.lines[0].en) for c in got] == [
        (1, False, "你好!"), (1, True, "你好!"), (2, False, "你好!"), (2, True, "你好!")]


def test_a_draft_steps_aside_when_the_sentence_ends():
    calls = []

    class Slow(Transcriber):
        def transcribe(self, audio, draft=None):
            calls.append(len(audio))
            time.sleep(0.2)
            return super().transcribe(audio, draft)

    got = []
    pipeline = Pipeline(Segmenter(), Voices(), Slow(), Translator(), got.append)
    pipeline.feed([Segment(1, ONE * 2, False, 16000)])  # two voices, so two transcripts
    time.sleep(0.05)
    pipeline.feed([Segment(1, ONE, True, 32000)])
    time.sleep(0.7)
    pipeline.close()
    assert len(calls) == 2 and [c.final for c in got] == [True]


def test_a_change_of_speaker_cuts_the_segment():
    segmenter, got = Segmenter(), []
    pipeline = Pipeline(segmenter, Voices(), Transcriber(), Translator(), got.append)
    pipeline.feed([Segment(4, ONE * 3, False, 16000)])
    time.sleep(0.1)
    pipeline.close()
    assert segmenter.asked == (4, 8000) and got == []


def test_nearly_equal_text_means_one_person():
    assert _same("西班牙人开始了长达三个世纪的殖民时期。", "西班牙人开始长达三个世纪的殖民时期。")
    assert not _same("我们明天晚上八点开始", "等一下我先接个电话")
    assert not _same("", "你好")


def test_settled_words_stay_until_the_sentence_is_complete():
    answers = {"他说": "He says so", "他说这个": "He said this is", "他说这个项目": "He said this project is",
               "他说这个项目做不完": "He said the project won't be done"}
    asked, got = [], []

    class Recorder(Translator):
        def translate(self, zh, start=""):
            asked.append(start)
            return answers[zh]

    pipeline = Pipeline(Segmenter(), Voices(), Transcriber(), Recorder(), got.append)
    for zh in list(answers)[:3]:
        pipeline._translate(Caption(1, False, (Line(0, zh),), live=True))
    pipeline._translate(Caption(1, False, (Line(0, "他说这个项目做不完"),), live=True))
    pipeline._translate(Caption(1, True, (Line(0, "他说这个项目做不完"),)))
    pipeline.close()
    assert asked == ["", "", "He", "He said this", ""]  # the complete sentence is translated afresh
    assert got[-1].lines[0].en == "He said the project won't be done"


def test_english_is_shown_as_said_and_mixed_speech_is_translated():
    class Speech(Transcriber):
        texts = {1: "Yeah, sounds good.", 4: "这个 deadline 太早了"}

    got = []
    pipeline = Pipeline(Segmenter(), Voices(), Speech(), Translator(), got.append)
    pipeline.feed([Segment(1, ONE, False), Segment(1, ONE, True), Segment(2, ONE * 4, True)])
    time.sleep(0.3)
    pipeline.close()
    said = {(c.id, line.zh, line.en) for c in got for line in c.lines}
    assert said == {(1, "Yeah, sounds good.", "Yeah, sounds good."), (2, "这个 deadline 太早了", "这个 DEADLINE 太早了!")}
