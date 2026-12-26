"""Shared encoder with taggers and a deep biaffine parser (Dozat and Manning)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .data import IGNORE

ARC, RELATION, DROPOUT = 500, 100, 0.33


class Biaffine(nn.Module):
    """x^T U y. The dependent always has a bias term, the head only for relations."""

    def __init__(self, width: int, labels: int, *, head_bias: bool):
        super().__init__()
        self.head_bias = head_bias
        self.weight = nn.Parameter(torch.zeros(labels, width + 1, width + head_bias))

    def forward(self, dependents, heads, *, paired: bool):
        """(batch, words, labels) for paired inputs, else (batch, words, heads)."""
        dependents = F.pad(dependents, (0, 1), value=1.0)
        if self.head_bias:
            heads = F.pad(heads, (0, 1), value=1.0)
        if paired:
            return torch.einsum("bwi,lij,bwj->bwl", dependents, self.weight, heads)
        return dependents @ self.weight[0] @ heads.transpose(1, 2)


def projection(width: int, size: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, size), nn.ELU(), nn.Dropout(DROPOUT))


class Parser(nn.Module):
    """The name ``heads`` gives these layers the learning rate of task heads."""

    def __init__(self, encoder: nn.Module, sizes: dict[str, int], dropout: float = 0.1):
        super().__init__()
        encoder.embeddings.word_embeddings.weight.requires_grad_(False)
        self.encoder, self.dropout = encoder, nn.Dropout(dropout)
        width = encoder.config.hidden_size
        self.heads = nn.ModuleDict(
            {
                "upos": nn.Linear(width, sizes["upos"]),
                "features": nn.Linear(width, sizes["features"]),
                "arc_dependent": projection(width, ARC),
                "arc_head": projection(width, ARC),
                "arc": Biaffine(ARC, 1, head_bias=False),
                "relation_dependent": projection(width, RELATION),
                "relation_head": projection(width, RELATION),
                "relation": Biaffine(RELATION, sizes["relations"], head_bias=True),
            }
        )

    def words(self, input_ids, attention_mask, starts):
        """Vectors of all possible heads: <s> stands for the root, then the words."""
        hidden = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        index = F.pad(starts, (1, 0)).unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
        return self.dropout(hidden.gather(1, index))

    def tags(self, nodes):
        return {n: self.heads[n](nodes[:, 1:]) for n in ("upos", "features")}

    def arcs(self, nodes, present):
        """Scores of every head for every word; padding and the word itself are out."""
        scores = self.heads["arc"](
            self.heads["arc_dependent"](nodes[:, 1:]),
            self.heads["arc_head"](nodes),
            paired=False,
        ).float()
        allowed = F.pad(present, (1, 0), value=True).unsqueeze(1)
        itself = torch.eye(present.shape[1], dtype=torch.bool, device=nodes.device)
        itself = F.pad(itself, (1, 0), value=False).unsqueeze(0)
        return scores.masked_fill(~allowed | itself, -1e9)

    def relations(self, nodes, heads):
        chosen = heads.clamp(min=0).unsqueeze(-1).expand(-1, -1, nodes.shape[-1])
        return self.heads["relation"](
            self.heads["relation_dependent"](nodes[:, 1:]),
            self.heads["relation_head"](nodes.gather(1, chosen)),
            paired=True,
        )


def loss(model: Parser, batch: dict, gold: dict):
    """(sum of the four mean losses, detached parts)."""
    nodes = model.words(batch["input_ids"], batch["attention_mask"], batch["starts"])
    scores = model.tags(nodes) | {
        "heads": model.arcs(nodes, gold["present"]),
        "relations": model.relations(nodes, gold["heads"]),
    }
    parts = {}
    for name, logits in scores.items():
        target = gold[name].reshape(-1)
        total = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            target,
            ignore_index=IGNORE,
            reduction="sum",
        )
        parts[name] = total / (target != IGNORE).sum().clamp(min=1)
    return sum(parts.values()), {k: v.detach() for k, v in parts.items()}
