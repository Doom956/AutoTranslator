"""Mandarin speech to Chinese text, using Qwen3-ASR on the graphics card."""
from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

from .capture import RATE
from .decode import Writer
from .paths import SPEECH_MODEL


@dataclass(frozen=True)
class Transcript:
    text: str
    tokens: tuple[int, ...] = ()


class Transcriber:
    def __init__(self, device: str = "cuda"):
        self._processor = AutoProcessor.from_pretrained(SPEECH_MODEL, local_files_only=True)
        self._model = AutoModelForMultimodalLM.from_pretrained(
            SPEECH_MODEL, local_files_only=True, dtype=torch.float16).to(device).eval()
        end = self._model.generation_config.eos_token_id
        self._end = set(end if isinstance(end, (list, tuple)) else [end])
        self._writer = Writer(self._model.model.language_model, self._model.lm_head)
        with torch.inference_mode():
            self._writer.step(0, 0)  # makes the recording now, not during the first sentence
        self.transcribe(np.zeros(RATE, np.float32))  # the first run is slow, so do it now

    @torch.inference_mode()
    def transcribe(self, audio: np.ndarray, draft: Transcript | None = None) -> Transcript:
        """What was said. A `draft` of the same speech makes this faster without steering the result:
        the model checks all of its tokens in one step, and carries on from the first it disagrees with.
        """
        inputs = self._processor.apply_transcription_request(
            audio=[audio], language=["Chinese"]).to(self._model.device, self._model.dtype)
        prompt = inputs.pop("input_ids")
        inputs.pop("attention_mask", None)
        guess = list(draft.tokens) if draft else []
        ids = torch.cat([prompt, prompt.new_tensor([guess], dtype=prompt.dtype)], 1) if guess else prompt
        out = self._model(input_ids=ids, **inputs, use_cache=True, logits_to_keep=len(guess) + 1)
        best = out.logits[0].argmax(-1).tolist()
        agreed = next((i for i, token in enumerate(guess) if best[i] != token), len(guess))
        tokens, token, start = guess[:agreed], best[agreed], prompt.shape[1]
        limit = int(len(audio) / RATE * 12) + 16  # nobody speaks faster, so this stops runaway text
        limit = min(limit, self._writer.room - start)
        if token not in self._end:
            self._writer.load(out.past_key_values, start + agreed)
        while token not in self._end and len(tokens) < limit:
            tokens.append(token)
            token = self._writer.step(token, start + len(tokens) - 1)
        text = self._processor.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        return Transcript(text, tuple(tokens))
