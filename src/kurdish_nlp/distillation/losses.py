"""Word-level losses for distillation. All return one value per word, unreduced.

Shapes: logits (batch, words, labels); teacher log-probabilities the same;
labels and weights (batch, words). A word without a gold label is ``IGNORE``.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from kurdish_nlp.multitask.encoding import IGNORE


def cross_entropy(logits, labels):
    flat = F.cross_entropy(
        logits.float().flatten(0, 1),
        labels.flatten(),
        ignore_index=IGNORE,
        reduction="none",
    )
    return flat.view(labels.shape)


def generalized_cross_entropy(logits, labels, q: float):
    """(1 - p^q) / q: cross-entropy as q -> 0, mean absolute error at q = 1.

    Zhang and Sabuncu (2018). A label that the model finds very unlikely pulls
    less than under cross-entropy, so isolated wrong labels are fitted later.
    """
    kept = labels != IGNORE
    log_p = logits.float().log_softmax(-1)
    chosen = log_p.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return torch.where(kept, -torch.expm1(q * chosen) / q, 0.0)


def distillation(logits, teacher_log_probs, temperature: float):
    """T^2 KL(teacher || student), both softened (Hinton et al., 2015).

    Log-probabilities serve as teacher logits: they differ by one constant per
    word, which the softmax removes.
    """
    target = (teacher_log_probs / temperature).log_softmax(-1)
    student = (logits.float() / temperature).log_softmax(-1)
    return temperature**2 * (target.exp() * (target - student)).sum(-1)


def grouped_distillation(logits, teacher_group_probs, groups):
    """KL(teacher || student) over groups of labels that both sides share.

    ``groups`` maps every student label to a group, shape (labels, groups), one
    hot. The student's group probability is the sum over its labels, so nothing
    has to be claimed about how a group divides into the student's finer labels.
    """
    log_p = logits.float().log_softmax(-1)
    hidden = torch.where(groups.T.bool(), 0.0, -torch.inf)  # (groups, labels)
    student = torch.logsumexp(log_p.unsqueeze(-2) + hidden, -1)
    target = teacher_group_probs
    return (torch.xlogy(target, target) - target * student).sum(-1)


def word_mean(values, words):
    """Sum over real words divided by their number; zero for an empty batch."""
    return (values * words).sum() / words.sum().clamp(min=1)
