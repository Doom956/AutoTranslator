"""Plays a very quiet tone from another process and checks who can hear it."""
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from captions.capture import RATE, Capture, list_apps
from mixer import is_muted

TONE = """
import io, wave, winsound, numpy as np
t = np.arange(48000 * 3) / 48000
pcm = (np.sin(2 * np.pi * 1000 * t) * 0.01 * 32767).astype("<i2")
f = io.BytesIO()
with wave.open(f, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000); w.writeframes(pcm.tobytes())
print("playing", flush=True)
winsound.PlaySound(f.getvalue(), winsound.SND_MEMORY)
"""


def share_of_1khz(audio):
    if not len(audio) or not np.abs(audio).max():
        return 0.0
    power = np.abs(np.fft.rfft(audio)) ** 2
    freq = np.fft.rfftfreq(len(audio), 1 / RATE)
    return power[(freq > 980) & (freq < 1020)].sum() / power.sum()


@pytest.fixture
def player():
    process = subprocess.Popen([sys.executable, "-c", TONE], stdout=subprocess.PIPE, text=True)
    process.stdout.readline()
    time.sleep(0.5)
    yield process
    process.kill()


def listen(pid, seconds=1.2):
    chunks = []
    capture = Capture(pid, chunks.append, on_error=lambda e: pytest.fail(str(e)))
    capture.start()
    time.sleep(seconds)
    capture.stop()
    return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)


def test_hears_only_the_chosen_app(player):
    if is_muted(player.pid):
        pytest.skip("Python is muted in the Windows volume mixer, so there is nothing to hear")
    apps = list_apps()
    chosen = listen(player.pid)
    other = listen(os.getpid(), 0.6)
    assert share_of_1khz(chosen) > 0.9
    assert np.abs(other).max() == 0
    assert any("python" in app.name.lower() for app in apps)


def test_quiet_app_still_delivers_time():
    audio = listen(os.getpid(), 1.0)
    assert 0.6 * RATE < len(audio) < 1.5 * RATE
    assert np.abs(audio).max() == 0
