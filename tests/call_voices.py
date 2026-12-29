"""Four different voices for the group call test.

The recordings only hold three people with enough clips. The fourth voice is made from unused clips
of the first person, played 15% slower, which also makes the voice deeper.
"""
import json

import numpy as np

from captions.capture import RATE
from captions.paths import HOME
from speech import clips

CACHE = HOME / "testdata" / "voices.json"


def four_voices():
    """Four lists of (audio, transcript), one list per person."""
    found = [c for c in clips() if 2 * RATE < len(c[0]) < 7 * RATE]
    if not CACHE.exists():
        CACHE.write_text(json.dumps(_group(found)))
    people = [[found[i][:2] for i in group] for group in json.loads(CACHE.read_text())]
    people[3] = [(np.interp(np.arange(0, len(a), 1 / 1.15), np.arange(len(a)), a).astype(np.float32), zh)
                 for a, zh in people[3]]
    return people


def _group(found):
    from captions.voices import Voices
    matcher = Voices()
    prints = np.stack([matcher.fingerprint(audio) for audio, _, _ in found])
    alike = prints @ prints.T
    groups, free = [], set(range(len(found)))
    while free:  # everyone who sounds like the clip with the most matches is one person
        centre = max(free, key=lambda i: sum(alike[i][j] > 0.6 for j in free))
        group = [j for j in sorted(free) if alike[centre][j] > 0.6]
        seen, unique = set(), []
        for j in group:
            if found[j][1] not in seen:
                seen.add(found[j][1])
                unique.append(j)
        groups.append(unique)
        free -= set(group)
    groups = sorted((g for g in groups if len(g) >= 3), key=len, reverse=True)
    if len(groups) < 3:
        raise SystemExit(f"Only {len(groups)} people have enough recordings: {[len(g) for g in groups]}")
    picked, texts = [], set()
    for group in [*groups[:3], groups[0]]:
        mine = [i for i in group if found[i][1] not in texts][:5]
        texts |= {found[i][1] for i in mine}
        picked.append(mine)
    return picked
