"""A lean writing loop for the speech model.

The standard library launches over 600 small operations for every token, and on Windows that
launching takes far longer than the maths. This does the same sums as transformers' Qwen3, but
records them once on the graphics card (a CUDA graph) and replays the recording for each token.
tests/test_models.py checks it against the standard library.
"""
import torch
from torch.nn import functional as F


class _Layer:
    def __init__(self, layer, room: int):
        attention, mlp = layer.self_attn, layer.mlp
        self.before, self.after = layer.input_layernorm.weight.float(), layer.post_attention_layernorm.weight.float()
        self.query_norm, self.key_norm = attention.q_norm.weight.float(), attention.k_norm.weight.float()
        self.qkv = torch.cat([attention.q_proj.weight, attention.k_proj.weight, attention.v_proj.weight])
        self.out = attention.o_proj.weight
        self.gate_up = torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight])
        self.down = mlp.down_proj.weight
        self.heads = attention.config.num_attention_heads
        self.pairs = attention.config.num_key_value_heads
        self.size = attention.head_dim
        shape = (1, self.heads, room, self.size)
        self.keys = self.out.new_zeros(shape)
        self.values = self.out.new_zeros(shape)


class Writer:
    """Continues text one token at a time from a prompt the full model has already read."""

    def __init__(self, language_model, head, room: int = 512):
        config = language_model.config
        assert config.hidden_act == "silu" and not getattr(config, "attention_bias", False)
        self._epsilon = config.rms_norm_eps
        self._layers = [_Layer(layer, room) for layer in language_model.layers]
        self._embed, self._head = language_model.embed_tokens.weight, head.weight
        self._norm = language_model.norm.weight.float()
        self._repeat = self._layers[0].heads // self._layers[0].pairs
        self.room = room
        self._places = torch.arange(room, device=self._head.device)
        self._token, self._at = self._places[:1].clone(), self._places[:1].clone()
        self._graph = self._next = None
        positions = self._places[None]
        cos, sin = language_model.rotary_emb(self._norm[None, None], positions)
        self._cos, self._sin = cos[0].to(self._head.dtype), sin[0].to(self._head.dtype)

    def load(self, cache, length: int) -> None:
        """Takes over the first `length` tokens that the full model has read."""
        for layer, read in zip(self._layers, cache.layers):
            layer.keys[:, :, :length] = read.keys[:, :, :length].repeat_interleave(self._repeat, 1)
            layer.values[:, :, :length] = read.values[:, :, :length].repeat_interleave(self._repeat, 1)

    def _rms(self, x, weight):
        return F.rms_norm(x.float(), weight.shape, weight, self._epsilon).to(x.dtype)

    def step(self, token: int, at: int) -> int:
        """The token after `token`, which sits at position `at`."""
        if at >= self.room:
            raise ValueError("This piece of speech is too long")
        self._token.fill_(token)
        self._at.fill_(at)
        if self._graph is None:
            self._record()
        self._graph.replay()
        return int(self._next)

    def _record(self) -> None:
        for _ in range(2):  # settles memory and kernels before recording
            self._sums()
        torch.cuda.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._next = self._sums()

    def _sums(self):
        """Every size here is fixed, which is what makes a recording possible."""
        at = self._at
        x = self._embed.index_select(0, self._token)[None]
        cos, sin = self._cos.index_select(0, at), self._sin.index_select(0, at)
        seen = (self._places <= at)[None, None, None]
        for layer in self._layers:
            heads, pairs, size = layer.heads, layer.pairs, layer.size
            mixed = F.linear(self._rms(x, layer.before), layer.qkv).view(1, heads + 2 * pairs, 1, size)
            query, key, value = mixed.split((heads, pairs, pairs), 1)
            turned = torch.cat([self._rms(query, layer.query_norm), self._rms(key, layer.key_norm)], 1)
            left, right = turned.chunk(2, -1)
            turned = turned * cos + torch.cat((-right, left), -1) * sin
            query, key = turned.split((heads, pairs), 1)
            layer.keys.index_copy_(2, at, key.repeat_interleave(self._repeat, 1))
            layer.values.index_copy_(2, at, value.repeat_interleave(self._repeat, 1))
            found = F.scaled_dot_product_attention(query, layer.keys, layer.values, attn_mask=seen)
            x = x + F.linear(found.reshape(1, 1, -1), layer.out)
            gate, up = F.linear(self._rms(x, layer.after), layer.gate_up).chunk(2, -1)
            x = x + F.linear(F.silu(gate) * up, layer.down)
        return F.linear(self._rms(x, self._norm), self._head).argmax()
