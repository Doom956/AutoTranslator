"""Uses the real models, so it needs the graphics card and the test recordings."""
import numpy as np
import pytest
import torch

from captions.asr import Transcriber
from captions.capture import RATE
from captions.translate import Translator
from captions.voices import Voices
from speech import DATA, clips, conversation, error_rate, mix


@pytest.fixture(scope="module")
def spoken():
    return [c for c in clips() if 4 * RATE < len(c[0]) < 7 * RATE]


@pytest.fixture(scope="module")
def transcriber():
    return Transcriber()


@pytest.fixture(scope="module")
def pair(spoken):
    man = next(c for c in spoken if c[2] == "MALE")
    woman = next(c for c in spoken if c[2] == "FEMALE")
    return man, woman


def test_mandarin_is_heard_correctly(transcriber, spoken):
    assert np.mean([error_rate(transcriber.transcribe(a).text, zh) for a, zh, _ in spoken[:6]]) < 0.1


@pytest.mark.skipif(not (DATA / "ascend").exists(), reason="needs the ASCEND recordings")
@pytest.mark.parametrize("language", ["mixed", "en", "zh"])
def test_real_conversation_is_understood(transcriber, language):
    said = [c for c in conversation(language) if len(c[0]) > 2 * RATE][:40]
    assert np.median([error_rate(transcriber.transcribe(a).text, text) for a, text in said]) < 0.15


def test_a_draft_never_changes_the_result(transcriber, spoken):
    audio, other = spoken[3][0], spoken[7][0]
    plain = transcriber.transcribe(audio)
    assert transcriber.transcribe(audio, transcriber.transcribe(audio[:len(audio) // 2])) == plain
    assert transcriber.transcribe(audio, transcriber.transcribe(other)) == plain


def test_two_people_at_once_are_told_apart(transcriber, pair):
    (a, zh_a, _), (b, zh_b, _) = pair
    voices = Voices()
    assert [v.lane for v in voices.split(a)] == [0]
    assert [v.lane for v in voices.split(b)] == [1]
    both = voices.split(mix(a, b))
    assert [v.lane for v in both] == [0, 1]
    assert error_rate(transcriber.transcribe(both[0].audio).text, zh_a) < 0.35
    assert error_rate(transcriber.transcribe(both[1].audio).text, zh_b) < 0.35


def test_one_person_is_not_split(spoken):
    voices = Voices()
    assert all(len(voices.split(a)) == 1 for a, _, _ in spoken[:25])


def test_translator_works_and_recovers():
    translator = Translator()
    try:
        first = translator.translate("我们明天晚上八点开始,你能来吗?")
        assert "tomorrow" in first.lower() and "8" in first
        assert translator.translate("我们明天晚上八点开始,你能来吗?", "Tomorrow night at").startswith("Tomorrow night at ")
        translator._process.kill()
        assert "tomorrow" in translator.translate("我们明天晚上八点开始,你能来吗?").lower()
    finally:
        translator.close()


def test_taking_turns_is_not_talking_at_once(pair):
    from captions.voices import turn_change
    voices, (a, b) = Voices(), (p[0] for p in pair)
    turns = np.concatenate([a[RATE:2 * RATE], b[RATE:2 * RATE]])
    assert abs(turn_change(voices.separate(turns)) - RATE) <= 0.25 * RATE
    assert turn_change(voices.separate(mix(a[RATE:3 * RATE], b[RATE:3 * RATE]))) is None


def test_the_fast_writer_matches_the_standard_library(transcriber, spoken):
    model, processor, same = transcriber._model, transcriber._processor, 0
    for audio, _, _ in spoken[:12]:
        inputs = processor.apply_transcription_request(audio=[audio], language=["Chinese"]).to("cuda", torch.float16)
        out = model.generate(**inputs, do_sample=False, max_new_tokens=150)[0, inputs["input_ids"].shape[1]:]
        text = processor.tokenizer.decode(out, skip_special_tokens=True).strip()
        same += text == transcriber.transcribe(audio).text
    assert same >= 11  # rounding on the graphics card can flip a near tie


def test_a_short_reply_goes_to_the_right_person(pair):
    voices, (a, b) = Voices(), (p[0] for p in pair)
    voices.split(a), voices.split(b)
    assert [v.lane for v in voices.split(b[2 * RATE:int(2.7 * RATE)])] == [1]
    assert len(voices._known) == 2
