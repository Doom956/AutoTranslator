"""Pulls overlapping voices apart and keeps each person on their own lane."""
import numpy as np
import torch
from speechbrain.lobes.features import Fbank
from speechbrain.lobes.models.dual_path import Decoder, Dual_Path_Model, Encoder, SBTransformerBlock
from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN

from .capture import RATE
from .lanes import Second, Voice
from .paths import SEPARATOR, VOICE_MATCHER

# How alike a fingerprint must be to count as the same person, by seconds of speech. Shorter speech gives
# a vaguer fingerprint: one person's own clips score 0.62 at 1.5 s but 0.32 at 0.5 s (lowest tenth), and
# other people 0.36 and 0.29 (highest tenth).
SAME_VOICE = ((1.5, 0.5), (1.0, 0.4), (0.0, 0.3))
LANES = 5


def turn_change(tracks: np.ndarray, step: int = RATE // 10) -> int | None:
    """Where one person stops and the other starts, or None if they talk at the same time."""
    count = tracks.shape[1] // step
    power = (tracks[:, :count * step].reshape(2, count, step) ** 2).mean(2) + 1e-12
    level = 10 * np.log10(power / power.max())
    heard = level.max(0) > -20
    together = heard & (np.abs(level[0] - level[1]) < 8)
    if together.sum() > 2:
        return None
    owner = np.where(heard & ~together, np.where(level[0] > level[1], 1, -1), 0)
    best, cut = -1, None
    for i in range(3, count - 2):
        before, after = owner[:i], owner[i:]
        right = max((before == 1).sum() + (after == -1).sum(), (before == -1).sum() + (after == 1).sum())
        if right > best and min(np.abs(before).sum(), np.abs(after).sum()) >= 3:
            best, cut = right, i
    if cut is None or np.abs(owner).sum() - best > 1:
        return None
    return cut * step


def _load(module, path, device):
    # weights_only refuses anything in the file that is not plain numbers
    module.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return module.to(device).eval()


class Voices:
    def __init__(self, device: str = "cuda"):
        def block():
            return SBTransformerBlock(num_layers=8, d_model=256, nhead=8, d_ffn=1024, dropout=0,
                                      use_positional_encoding=True, norm_before=True)
        self._device = device
        self._known: list[np.ndarray] = []
        self._encoder = _load(Encoder(kernel_size=16, out_channels=256), SEPARATOR / "encoder.ckpt", device)
        self._masks = _load(Dual_Path_Model(num_spks=2, in_channels=256, out_channels=256, num_layers=2, K=250,
                                            intra_model=block(), inter_model=block(), norm="ln",
                                            linear_layer_after_inter_intra=False, skip_around_intra=True),
                            SEPARATOR / "masknet.ckpt", device)
        self._decoder = _load(Decoder(in_channels=256, out_channels=1, kernel_size=16, stride=8, bias=False),
                              SEPARATOR / "decoder.ckpt", device)
        self._mel = Fbank(n_mels=80).to(device)
        self._matcher = _load(ECAPA_TDNN(80, channels=[1024, 1024, 1024, 1024, 3072], kernel_sizes=[5, 3, 3, 3, 1],
                                         dilations=[1, 2, 3, 4, 1], attention_channels=128, lin_neurons=192),
                              VOICE_MATCHER / "embedding_model.ckpt", device)

    @torch.inference_mode()
    def separate(self, audio: np.ndarray) -> np.ndarray:
        """Two tracks, shape (2, samples)."""
        # Rounding up to 2 s steps keeps the graphics card to a few block sizes. With a new size
        # for every sentence, its memory slowly fills up.
        padded = np.pad(audio, (0, -len(audio) % (2 * RATE)))
        mix = torch.from_numpy(padded).to(self._device)[None]
        with torch.autocast(self._device, torch.float16, enabled=self._device == "cuda"):
            encoded = self._encoder(mix)
            masked = encoded[None] * self._masks(encoded)
        tracks = torch.stack([self._decoder(m.float()).reshape(-1) for m in masked])
        out = np.zeros((2, len(audio)), np.float32)
        size = min(len(audio), tracks.shape[1])
        out[:, :size] = tracks[:, :size].cpu().numpy()
        return out

    @torch.inference_mode()
    def fingerprint(self, audio: np.ndarray) -> np.ndarray:
        mel = self._mel(torch.from_numpy(audio).to(self._device)[None])
        vector = self._matcher(mel - mel.mean(1, keepdim=True)).reshape(-1)
        return torch.nn.functional.normalize(vector, dim=0).cpu().numpy()

    def _two(self, tracks: np.ndarray) -> list[np.ndarray] | None:
        """Both fingerprints if the tracks hold two people, else None."""
        loudness = (tracks ** 2).mean(1)
        if 10 * np.log10((loudness.min() + 1e-12) / (loudness.max() + 1e-12)) <= -15:
            return None
        prints = [self.fingerprint(t) for t in tracks]
        return prints if prints[0] @ prints[1] < 0.6 else None

    def second(self, audio: np.ndarray) -> Second | None:
        """Quick check of the last two seconds for a second voice. It may cry wolf, but on the test
        recordings it caught every overlap, down to a one-second interruption."""
        recent = audio[-2 * RATE:]
        if len(recent) < RATE:
            return None
        tracks = self.separate(recent)
        if not self._two(tracks):
            return None
        change = turn_change(tracks)
        return Second(None if change is None else len(audio) - len(recent) + change)

    def alone(self, audio: np.ndarray) -> Voice:
        """For live drafts of one person: names the lane without learning from it."""
        return Voice(self._lane(self.fingerprint(audio), len(audio), learn=False), audio)

    def split(self, audio: np.ndarray, learn: bool = True) -> list[Voice]:
        """One voice, or two if people overlap. Drafts pass `learn=False` so half a word never
        becomes a new person.

        The limits come from measurements on Mandarin recordings (tests/bench.py). One speaker leaves
        a second track that is under -25 dB, or that is plainly the same voice (0.77). Two speakers
        leave one above -12 dB with a likeness of 0.43 at most.
        """
        if len(audio) >= RATE:
            try:
                tracks = self.separate(audio)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()  # a game may be using the card, so caption without separating
                tracks = None
            if tracks is not None and (prints := self._two(tracks)):
                first = self._lane(prints[0], len(audio), learn)
                second = self._lane(prints[1], len(audio), learn, taken=first)
                return sorted([Voice(first, tracks[0]), Voice(second, tracks[1])], key=lambda v: v.lane)
        return [Voice(self._lane(self.fingerprint(audio), len(audio), learn), audio)]

    def _lane(self, fingerprint: np.ndarray, samples: int, learn: bool, taken: int | None = None) -> int:
        limit = next(like for seconds, like in SAME_VOICE if samples >= seconds * RATE)
        likeness = {i: float(known @ fingerprint) / np.linalg.norm(known)
                    for i, known in enumerate(self._known) if i != taken}
        best = max(likeness, key=likeness.get, default=None)
        full = len(self._known) >= LANES and best is not None
        if best is not None and (full or likeness[best] >= limit):
            if learn and likeness[best] >= SAME_VOICE[0][1]:
                self._known[best] = 0.8 * self._known[best] + 0.2 * fingerprint
            return best
        if learn and samples >= RATE:  # a grunt is not enough to meet someone new
            self._known.append(fingerprint)
            return len(self._known) - 1
        return len(self._known) + (taken == len(self._known))
