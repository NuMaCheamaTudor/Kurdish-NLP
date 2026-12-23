"""Shared XLM-R encoder with one linear head per label inventory."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .encoding import IGNORE
from .tasks import HEADS, TASKS


class MultitaskModel(nn.Module):
    """Each batch belongs to one task, so only that task's head receives gradient."""

    def __init__(
        self,
        encoder: nn.Module,
        tasks: list[str],
        *,
        dropout: float = 0.1,
        freeze_embeddings: bool = False,
    ):
        super().__init__()
        if freeze_embeddings:
            # 192M of XLM-R's 278M parameters; layers and heads stay trainable.
            encoder.embeddings.word_embeddings.weight.requires_grad_(False)
        self.encoder = encoder
        self.tasks = sorted(tasks)
        names = sorted({TASKS[t].head for t in tasks})
        width = encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({n: nn.Linear(width, len(HEADS[n])) for n in names})
        for head in self.heads.values():
            nn.init.normal_(head.weight, std=0.02)
            nn.init.zeros_(head.bias)

    def forward(self, task: str, input_ids, attention_mask, starts):
        """Logits of shape (batch, words, labels); language ID has one 'word'."""
        spec = TASKS[task]
        hidden = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        if spec.kind == "lid":
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = ((hidden * mask).sum(1) / mask.sum(1)).unsqueeze(1)
        else:
            pooled = hidden.gather(
                1, starts.unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
            )
        return self.heads[spec.head](self.dropout(pooled))


def task_loss(logits, labels):
    """Mean over labelled words. A fully masked batch gives a zero, not NaN."""
    flat = labels.reshape(-1)
    total = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        flat,
        ignore_index=IGNORE,
        reduction="sum",
    )
    return total / (flat != IGNORE).sum().clamp(min=1)


def load_encoder(path, state: dict | None = None):
    from transformers import AutoModel

    encoder = AutoModel.from_pretrained(
        path, local_files_only=True, add_pooling_layer=False
    )
    if state is not None:
        encoder.load_state_dict(state, strict=True)
    return encoder


def parameter_groups(model: MultitaskModel, encoder_lr, head_lr, weight_decay):
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        is_head = name.startswith("heads.")
        decay = parameter.ndim > 1
        key = (is_head, decay)
        groups.setdefault(
            key,
            {
                "params": [],
                "lr": head_lr if is_head else encoder_lr,
                "weight_decay": weight_decay if decay else 0.0,
            },
        )["params"].append(parameter)
    return [groups[key] for key in sorted(groups)]


__all__ = ["MultitaskModel", "load_encoder", "parameter_groups", "task_loss", "torch"]
