import numpy as np
import pytest

from captions.capture import RATE
from captions.segment import Segmenter
from speech import clips


@pytest.fixture(scope="module")
def spoken():
    return [c[0] for c in clips()]


def feed(audio, **options):
    segmenter, found = Segmenter(**options), []
    for i in range(0, len(audio), 480):
        found += segmenter.feed(audio[i:i + 480])
    return found


def quiet(seconds):
    return np.zeros(int(seconds * RATE), np.float32)


def test_silence_and_noise_give_nothing():
    noise = np.random.default_rng(0).standard_normal(RATE * 4).astype(np.float32) * 0.02
    assert feed(quiet(3)) == []
    assert feed(noise) == []


def test_sentence_gives_drafts_then_one_final(spoken):
    found = feed(np.concatenate([quiet(1), spoken[0], quiet(1)]))
    assert [s.final for s in found].count(True) == 1 and found[-1].final and len(found) > 2
    assert len({s.id for s in found}) == 1
    assert len(found[-1].audio) > 0.9 * len(spoken[0])


def test_talking_without_a_pause_is_cut_and_nothing_is_lost(spoken):
    frames = np.concatenate([c[:len(c) // 480 * 480] for c in spoken[:20]]).reshape(-1, 480)
    talk = frames[np.abs(frames).max(1) > 0.02].reshape(-1)[:30 * RATE]  # pauses removed
    assert len(talk) == 30 * RATE
    finals = [s for s in feed(np.concatenate([talk, quiet(1)])) if s.final]
    assert len(finals) >= 3
    assert all(len(s.audio) <= 12.1 * RATE for s in finals)
    assert sum(len(s.audio) for s in finals) > 0.95 * len(talk)


def test_cut_ends_one_segment_and_starts_the_next(spoken):
    segmenter, found = Segmenter(), []
    audio = np.concatenate([spoken[30], quiet(1)])
    for i in range(0, len(audio), 480):
        found += segmenter.feed(audio[i:i + 480])
        if i == 480 * 60:
            segmenter.cut(1, RATE)
    first, second = [s for s in found if s.final][:2]
    assert (first.id, second.id) == (1, 2) and abs(len(first.audio) - RATE) < 600
    assert len(first.audio) + len(second.audio) > 0.95 * len(spoken[30])
