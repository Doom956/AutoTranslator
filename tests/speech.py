"""Loads the test recordings and scores transcripts.

Mandarin read aloud: Google FLEURS, CC BY 4.0. Mandarin-English conversation: ASCEND, CC BY-SA 4.0.
"""
import json
import re
import unicodedata

import numpy as np
import soundfile

from captions.capture import RATE
from captions.paths import HOME

DATA = HOME / "testdata"


def clips():
    """[(audio, transcript, gender)], longest silence trimmed, shortest clips first."""
    found = []
    for row in (DATA / "dev.tsv").read_text(encoding="utf-8").splitlines():
        cells = row.split("\t")
        path = DATA / cells[1]
        if path.exists():
            audio, rate = soundfile.read(path, dtype="float32")
            assert rate == RATE
            loud = np.flatnonzero(np.abs(audio) > 0.02 * np.abs(audio).max())
            audio = audio[loud[0]:loud[-1]]
            found.append((audio * 0.1 / np.sqrt(np.mean(audio ** 2)), cells[2], cells[-1]))
    return sorted(found, key=lambda c: len(c[0]))


def conversation(language):
    """[(audio, transcript)] from real conversation. `language` is "mixed", "en" or "zh"."""
    folder = DATA / "ascend"
    found = []
    for name, text, spoken, *_ in json.loads((folder / "rows.json").read_text(encoding="utf-8")):
        if spoken == language:
            audio, rate = soundfile.read(folder / name, dtype="float32")
            assert rate == RATE
            found.append((audio * 0.1 / max(1e-4, np.sqrt(np.mean(audio ** 2))), text))
    return found


def plain(text):
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", text)).lower()


def error_rate(heard, truth):
    """Share of characters wrong: 0 is perfect."""
    a, b = plain(heard), plain(truth)
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1] / max(1, len(b))


def mix(a, b, offset=0):
    out = np.zeros(max(len(a), len(b) + offset), np.float32)
    out[:len(a)] += a
    out[offset:offset + len(b)] += b
    return out


def part_error(heard, truth):
    """Like error_rate, but `truth` may sit anywhere inside `heard`."""
    a, b = plain(heard), plain(truth)
    row = list(range(len(b) + 1))
    best = row[-1]
    for x in a:
        last, row[0] = row[0], 0
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
        best = min(best, row[-1])
    return best / max(1, len(b))
