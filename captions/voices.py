"""Pulls overlapping voices apart and keeps each person on their own lane."""
from dataclasses import dataclass

import numpy as np
import torch
from speechbrain.lobes.features import Fbank
from speechbrain.lobes.models.dual_path import Decoder, Dual_Path_Model, Encoder, SBTransformerBlock
from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN

from .capture import RATE
from .paths import SEPARATOR, VOICE_MATCHER

SAME_VOICE = 0.4  # different people scored 0.39 at most, one person's own clips 0.7 typically
LANES = 5


@dataclass(frozen=True)
class Voice:
    lane: int
    audio: np.ndarray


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
            if tracks is not None:
                loudness = (tracks ** 2).mean(1)
                if 10 * np.log10((loudness.min() + 1e-12) / (loudness.max() + 1e-12)) > -15:
                    prints = [self.fingerprint(t) for t in tracks]
                    if prints[0] @ prints[1] < 0.6:
                        first = self._lane(prints[0], learn)
                        second = self._lane(prints[1], learn, taken=first)
                        return sorted([Voice(first, tracks[0]), Voice(second, tracks[1])], key=lambda v: v.lane)
        return [Voice(self._lane(self.fingerprint(audio), learn and len(audio) >= RATE), audio)]

    def _lane(self, fingerprint: np.ndarray, learn: bool, taken: int | None = None) -> int:
        likeness = {i: float(known @ fingerprint) / np.linalg.norm(known)
                    for i, known in enumerate(self._known) if i != taken}
        best = max(likeness, key=likeness.get, default=None)
        full = len(self._known) >= LANES and best is not None
        if best is not None and (full or likeness[best] >= SAME_VOICE):
            if learn and likeness[best] >= SAME_VOICE:
                self._known[best] = 0.8 * self._known[best] + 0.2 * fingerprint
            return best
        if learn:
            self._known.append(fingerprint)
            return len(self._known) - 1
        return len(self._known) + (taken == len(self._known))
