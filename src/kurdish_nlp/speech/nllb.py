"""NLLB-200 on Apple's GPU with MLX: the network, greedy and beam search.

One sentence is translated at a time, into all wanted languages at once. The rows of a
batch then share one source, so nothing is padded and a result never depends on what
else is being translated.

Weights come from ``checkpoints.convert``. They hold only the output rows that Kurdish
needs (``vocabulary.py``); ``kept`` maps those rows back to NLLB's subword numbers.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mlx.core as mx
from mlx import nn

PAD, END = 1, 2


def positions(start: int, length: int, size: int) -> mx.array:
    """Sinusoids as in M2M-100: sines first, numbering starts after the padding."""
    half = size // 2
    step = mx.exp(mx.arange(half) * -(math.log(10000) / (half - 1)))
    at = (mx.arange(start, start + length) + PAD + 1)[:, None] * step[None, :]
    return mx.concatenate([mx.sin(at), mx.cos(at)], axis=1)


class Attention(nn.Module):
    def __init__(self, size: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q_proj, self.k_proj = nn.Linear(size, size), nn.Linear(size, size)
        self.v_proj, self.out_proj = nn.Linear(size, size), nn.Linear(size, size)

    def split(self, x: mx.array) -> mx.array:
        rows, length, size = x.shape
        return x.reshape(rows, length, self.heads, size // self.heads).swapaxes(1, 2)

    def keys(self, x: mx.array) -> tuple[mx.array, mx.array]:
        return self.split(self.k_proj(x)), self.split(self.v_proj(x))

    def __call__(self, x: mx.array, memory, mask=None) -> mx.array:
        query = self.split(self.q_proj(x))
        scale = query.shape[-1] ** -0.5
        found = mx.fast.scaled_dot_product_attention(
            query, *memory, scale=scale, mask=mask
        )
        return self.out_proj(found.swapaxes(1, 2).reshape(x.shape))


class EncoderLayer(nn.Module):
    def __init__(self, size: int, heads: int, inner: int) -> None:
        super().__init__()
        self.self_attn = Attention(size, heads)
        self.self_attn_layer_norm = nn.LayerNorm(size)
        self.fc1, self.fc2 = nn.Linear(size, inner), nn.Linear(inner, size)
        self.final_layer_norm = nn.LayerNorm(size)

    def __call__(self, x: mx.array) -> mx.array:
        y = self.self_attn_layer_norm(x)
        x = x + self.self_attn(y, self.self_attn.keys(y))
        return x + self.fc2(nn.relu(self.fc1(self.final_layer_norm(x))))


class DecoderLayer(EncoderLayer):
    def __init__(self, size: int, heads: int, inner: int) -> None:
        super().__init__(size, heads, inner)
        self.encoder_attn = Attention(size, heads)
        self.encoder_attn_layer_norm = nn.LayerNorm(size)

    def step(self, x: mx.array, past, source, mask=None):
        y = self.self_attn_layer_norm(x)
        new = self.self_attn.keys(y)
        if past is not None:
            new = tuple(
                mx.concatenate([a, b], axis=2) for a, b in zip(past, new, strict=True)
            )
        x = x + self.self_attn(y, new, mask)
        x = x + self.encoder_attn(self.encoder_attn_layer_norm(x), source)
        return x + self.fc2(nn.relu(self.fc1(self.final_layer_norm(x)))), new


class Stack(nn.Module):
    def __init__(self, layer, count: int, size: int, heads: int, inner: int) -> None:
        super().__init__()
        self.layers = [layer(size, heads, inner) for _ in range(count)]
        self.layer_norm = nn.LayerNorm(size)


class Network(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        size, heads, inner = config["size"], config["heads"], config["inner"]
        self.size, self.kept = size, mx.zeros((config["outputs"],), mx.int32)
        self.shared = nn.Embedding(config["inputs"], size)
        self.encoder = Stack(EncoderLayer, config["layers"], size, heads, inner)
        self.decoder = Stack(DecoderLayer, config["layers"], size, heads, inner)
        self.output = nn.Linear(size, config["outputs"], bias=False)

    def embed(self, ids: mx.array, start: int = 0) -> mx.array:
        x = self.shared(ids) * math.sqrt(self.size)
        return x + positions(start, ids.shape[1], self.size).astype(x.dtype)

    def encode(self, ids: mx.array) -> list:
        """What every decoder layer looks up in the source."""
        x = self.embed(ids)
        for layer in self.encoder.layers:
            x = layer(x)
        x = self.encoder.layer_norm(x)
        return [layer.encoder_attn.keys(x) for layer in self.decoder.layers]

    def decode(self, ids: mx.array, source: list, past: list | None = None):
        """Scores of the next subword, and the memory for the step after it."""
        start = past[0][0].shape[2] if past else 0
        x, length, memory = self.embed(ids, start), ids.shape[1], []
        mask = None
        if length > 1:
            mask = nn.MultiHeadAttention.create_additive_causal_mask(length, x.dtype)
        for i, layer in enumerate(self.decoder.layers):
            x, new = layer.step(x, past[i] if past else None, source[i], mask)
            memory.append(new)
        return self.output(self.decoder.layer_norm(x[:, -1])), memory


def load(folder: Path) -> Network:
    config = json.loads((folder / "config.json").read_text("utf-8"))
    network = Network(config)
    if bits := config.get("bits"):
        nn.quantize(network, group_size=64, bits=bits, class_predicate=quantized)
    network.load_weights(str(folder / "model.safetensors"))
    network.eval()
    mx.eval(network.parameters())
    return network


def quantized(_: str, module: nn.Module) -> bool:
    return isinstance(module, (nn.Linear, nn.Embedding))


def repeat(memory: list, times: int) -> list:
    return [tuple(mx.repeat(part, times, axis=0) for part in layer) for layer in memory]


def generate(
    network: Network,
    source: list[int],
    targets: list[int],
    *,
    beam: int = 1,
    longest: int,
) -> list[list[int]]:
    """Subword numbers for each target language, without the language and end marks.

    ``beam`` 1 is greedy search. Beam search ranks hypotheses by their mean
    log-probability and stops when no open one can win. Both give the same subwords as
    ``generate`` of Transformers with ``early_stopping=False`` and length penalty 1.
    """
    memory = network.encode(mx.array([source]))
    memory = repeat(memory, len(targets))
    first = mx.array([[END, target] for target in targets])
    scores, past = network.decode(first, memory)
    kept = network.kept.tolist()
    if beam == 1:
        return _greedy(network, scores, memory, past, kept, len(targets), longest)
    return _beam(network, scores, memory, past, kept, len(targets), beam, longest)


def _greedy(network, scores, memory, past, kept, rows, longest) -> list[list[int]]:
    written, open_ = [[] for _ in range(rows)], [True] * rows
    chosen = mx.argmax(scores, axis=-1)
    for _ in range(longest):
        # Start the next step on the GPU while Python looks at this one.
        scores, past = network.decode(network.kept[chosen][:, None], memory, past)
        following = mx.argmax(scores, axis=-1)
        mx.async_eval(following)
        for row, column in enumerate(chosen.tolist()):
            open_[row] = open_[row] and kept[column] != END
            if open_[row]:
                written[row].append(kept[column])
        if not any(open_):
            break
        chosen = following
    return written


def _beam(network, scores, memory, past, kept, rows, beam, longest) -> list[list[int]]:
    end = kept.index(END)
    memory, past = repeat(memory, beam), repeat(past, beam)
    hypotheses = [[[] for _ in range(beam)] for _ in range(rows)]
    finished: list[list[tuple[float, list[int]]]] = [[] for _ in range(rows)]
    totals = mx.array([[0.0] + [-1e9] * (beam - 1)] * rows).reshape(-1)
    scores = mx.repeat(scores, beam, axis=0)
    done = [False] * rows
    for length in range(1, longest + 1):
        chances = scores.astype(mx.float32)
        chances = chances - mx.logsumexp(chances, axis=-1, keepdims=True)
        width = chances.shape[-1]
        flat = (chances + totals[:, None]).reshape(rows, beam * width)
        # Twice the beam: at most ``beam`` of these can end a sentence.
        best = mx.argpartition(-flat, 2 * beam, axis=-1)[:, : 2 * beam]
        values = mx.take_along_axis(flat, best, axis=-1)
        mx.eval(best, values)
        order, tokens, sums = [], [], []
        size = length + 1  # The language mark counts as a written subword.
        for row, (places, found) in enumerate(
            zip(best.tolist(), values.tolist(), strict=True)
        ):
            ranked = sorted(zip(found, places, strict=True), reverse=True)
            alive = []
            for rank, (total, place) in enumerate(ranked):
                parent, column = divmod(place, width)
                if column == end:
                    if not done[row] and rank < beam:
                        finished[row].append((total / size, hypotheses[row][parent]))
                elif len(alive) < beam:
                    alive.append((total, parent, column))
            hypotheses[row] = [hypotheses[row][p] + [kept[c]] for _, p, c in alive]
            order += [row * beam + p for _, p, _ in alive]
            tokens += [c for _, _, c in alive]
            sums += [t for t, _, _ in alive]
            if not done[row] and length == longest:
                finished[row] += [
                    (total / size, written)
                    for (total, _, _), written in zip(
                        alive, hypotheses[row], strict=True
                    )
                ]
            finished[row] = sorted(finished[row], reverse=True)[:beam]
            if (
                len(finished[row]) == beam
                and finished[row][-1][0] >= ranked[0][0] / size
            ):
                done[row] = True
        if all(done) or length == longest:
            break
        index = mx.array(order)
        past = [tuple(part[index] for part in layer) for layer in past]
        totals = mx.array(sums)
        ids = network.kept[mx.array(tokens)][:, None]
        scores, past = network.decode(ids, memory, past)
    return [found[0][1] for found in finished]
