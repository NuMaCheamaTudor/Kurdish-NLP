"""Word-aligned subword encoding and a deterministic, resumable batch schedule."""

from __future__ import annotations

import random

from .tasks import HEADS, TASKS

IGNORE = -100
BUCKET = 32


def encode(tokenizer, rows: list[dict], task: str, max_subwords: int) -> list[dict]:
    """Encode every word; long records become consecutive windows, never truncated.

    ``starts`` holds the position of each word's first subword. A word without any
    subword points at ``<s>`` (position 0) so that it still gets a prediction.
    """
    spec, budget = TASKS[task], max_subwords - 2
    index = {label: i for i, label in enumerate(HEADS[spec.head])}
    encoded = tokenizer(
        [r["tokens"] for r in rows],
        is_split_into_words=True,
        add_special_tokens=False,
        truncation=False,
    )
    items = []
    for number, row in enumerate(rows):
        pieces = [[] for _ in row["tokens"]]
        for token_id, word in zip(
            encoded["input_ids"][number], encoded.word_ids(number)
        ):
            pieces[word].append(token_id)
        # A single word longer than a window keeps its leading subwords only.
        pieces = [p[:budget] for p in pieces]
        if spec.kind == "lid":
            flat = [t for p in pieces for t in p][:budget]
            items.append(
                {
                    "record": number,
                    "first_word": 0,
                    "ids": flat,
                    "starts": [0],
                    "labels": [index[row["labels"]]],
                    "pooled": True,
                }
            )
            continue
        window = {
            "record": number,
            "first_word": 0,
            "ids": [],
            "starts": [],
            "labels": [],
        }
        for word, (piece, label) in enumerate(zip(pieces, row["labels"])):
            if window["ids"] and len(window["ids"]) + len(piece) > budget:
                items.append(window)
                window = {
                    "record": number,
                    "first_word": word,
                    "ids": [],
                    "starts": [],
                    "labels": [],
                }
            window["starts"].append(len(window["ids"]) + 1 if piece else 0)
            window["labels"].append(IGNORE if label is None else index[label])
            window["ids"] += piece
        items.append(window)
    return items


def collate(items: list[dict], tokenizer, device):
    """Pad to a multiple of BUCKET, with word and subword axes of equal length.

    Language ID pools the whole text, so its batches have exactly one "word".

    A handful of fixed shapes avoids recompiling the MPS graph for every batch,
    which was measured to be about ten times slower on Apple hardware.
    """
    import torch

    width = max(max(len(i["ids"]) + 2, len(i["starts"])) for i in items)
    width = -(-width // BUCKET) * BUCKET
    words = 1 if items[0].get("pooled") else width
    bos, eos, pad = (
        tokenizer.bos_token_id,
        tokenizer.eos_token_id,
        tokenizer.pad_token_id,
    )
    ids, mask, starts, labels = [], [], [], []
    for item in items:
        sequence = [bos, *item["ids"], eos]
        fill = width - len(sequence)
        ids.append(sequence + [pad] * fill)
        mask.append([1] * len(sequence) + [0] * fill)
        gap = words - len(item["starts"])
        starts.append(item["starts"] + [0] * gap)
        labels.append(item["labels"] + [IGNORE] * gap)
    return {
        "input_ids": torch.tensor(ids, device=device),
        "attention_mask": torch.tensor(mask, device=device),
        "starts": torch.tensor(starts, device=device),
        "labels": torch.tensor(labels, device=device),
    }


def epoch_batches(items: list[dict], size: int, rng: random.Random) -> list[list[int]]:
    """Shuffle, then sort by length within pools of 50 batches to limit padding."""
    order = list(range(len(items)))
    rng.shuffle(order)
    batches = []
    for start in range(0, len(order), size * 50):
        pool = sorted(
            order[start : start + size * 50], key=lambda i: (len(items[i]["ids"]), i)
        )
        batches += [pool[i : i + size] for i in range(0, len(pool), size)]
    rng.shuffle(batches)
    return batches


def schedule(
    datasets: dict[str, list[dict]],
    *,
    epochs: int,
    batch_size: int,
    seed: int,
    sampling: str = "proportional",
) -> list[tuple[str, list[int]]]:
    """The complete (task, item indices) plan; a pure function of its arguments.

    proportional  every task sees exactly ``epochs`` passes over its own data
    uniform       same total number of steps, divided equally between tasks
    sqrt          same total, shares proportional to sqrt(steps per epoch)
    """
    natural = {t: -(-len(d) // batch_size) * epochs for t, d in datasets.items()}
    total = sum(natural.values())
    if sampling == "proportional":
        steps = natural
    elif sampling in {"uniform", "sqrt"}:
        power = 0.0 if sampling == "uniform" else 0.5
        weights = {t: n**power for t, n in natural.items()}
        scale = total / sum(weights.values())
        steps = {t: max(1, round(w * scale)) for t, w in weights.items()}
    else:
        raise ValueError(f"Unknown sampling strategy {sampling!r}")
    plan = []
    for task in sorted(datasets):
        rng = random.Random(f"{seed}:{task}")
        batches: list[list[int]] = []
        while len(batches) < steps[task]:
            batches += epoch_batches(datasets[task], batch_size, rng)
        plan += [(task, batch) for batch in batches[: steps[task]]]
    random.Random(f"{seed}:order").shuffle(plan)
    return plan
