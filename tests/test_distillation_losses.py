"""Losses against independent implementations, limits and gradients."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kurdish_nlp.distillation.losses import (
    cross_entropy,
    distillation,
    generalized_cross_entropy,
    grouped_distillation,
    word_mean,
)
from kurdish_nlp.multitask.encoding import IGNORE
from kurdish_nlp.multitask.model import task_loss


@pytest.fixture
def batch():
    torch.manual_seed(0)
    logits = torch.randn(3, 5, 7, dtype=torch.float64)
    labels = torch.randint(0, 7, (3, 5))
    labels[0, 3:] = IGNORE
    return logits, labels


def softmax(row):
    top = max(row)
    values = [math.exp(x - top) for x in row]
    return [v / sum(values) for v in values]


def test_mean_cross_entropy_equals_the_joint_model_loss(batch):
    logits, labels = batch
    mine = word_mean(cross_entropy(logits, labels), labels != IGNORE)
    assert torch.allclose(mine, task_loss(logits, labels))


def test_distillation_matches_the_definition(batch):
    logits, _ = batch
    teacher = torch.randn(3, 5, 7, dtype=torch.float64)
    result = distillation(logits, teacher.log_softmax(-1), 2.0)
    for b in range(3):
        for w in range(5):
            p = softmax([x / 2 for x in teacher[b, w].tolist()])
            q = softmax([x / 2 for x in logits[b, w].tolist()])
            expected = 4 * sum(a * math.log(a / c) for a, c in zip(p, q))
            assert result[b, w].item() == pytest.approx(expected, abs=1e-5)


def test_distillation_is_zero_only_for_an_equal_student(batch):
    logits, _ = batch
    same = distillation(logits, logits.log_softmax(-1), 2.0)
    assert same.abs().max() < 1e-5
    assert (distillation(logits, -logits.log_softmax(-1), 2.0) > 0).all()


def test_one_hot_teacher_at_temperature_one_equals_cross_entropy(batch):
    logits, labels = batch
    labels = labels.clamp(min=0)
    teacher = torch.full_like(logits, -1e4).scatter(-1, labels.unsqueeze(-1), 0.0)
    result = distillation(logits, teacher, 1.0)
    assert torch.allclose(result.float(), cross_entropy(logits, labels), atol=1e-5)


def test_generalized_cross_entropy_limits_and_smaller_pull(batch):
    logits, labels = batch
    near_zero = generalized_cross_entropy(logits, labels, 1e-6)
    assert torch.allclose(near_zero, cross_entropy(logits, labels), atol=1e-4)
    p = logits.softmax(-1).gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    kept = labels != IGNORE
    assert torch.allclose(
        generalized_cross_entropy(logits, labels, 1.0)[kept],
        (1 - p)[kept].float(),
        atol=1e-6,
    )
    unlikely = torch.tensor([[[0.0, 8.0]]], requires_grad=True)
    gold = torch.tensor([[0]])
    slopes = []
    for loss in (
        cross_entropy(unlikely, gold),
        generalized_cross_entropy(unlikely, gold, 0.7),
    ):
        slopes.append(torch.autograd.grad(loss.sum(), unlikely)[0].abs().max().item())
    assert slopes[1] < 0.02 * slopes[0]


def test_grouped_distillation_sums_student_labels(batch):
    logits, _ = batch
    member = [0, 0, 1, 1, 2, 2, 0]  # Seven labels in three groups.
    groups = torch.zeros(7, 3)
    groups[torch.arange(7), torch.tensor(member)] = 1
    target = torch.tensor([0.7, 0.3, 0.0]).expand(3, 5, 3)
    result = grouped_distillation(logits, target, groups)
    q = np.zeros((3, 5, 3))
    probabilities = logits.softmax(-1).numpy()
    for label, group in enumerate(member):
        q[..., group] += probabilities[..., label]
    expected = 0.7 * np.log(0.7 / q[..., 0]) + 0.3 * np.log(0.3 / q[..., 1])
    assert np.allclose(result.numpy(), expected, atol=1e-5)


def test_gradients_are_finite_and_reach_only_real_words(batch):
    logits, labels = batch
    logits = logits.float().requires_grad_()
    words = labels != IGNORE
    groups = torch.eye(7)
    teacher = torch.randn(3, 5, 7).log_softmax(-1)
    total = (
        generalized_cross_entropy(logits, labels, 0.7)
        + distillation(logits, teacher, 2.0)
        + grouped_distillation(logits, teacher.exp(), groups)
    )
    word_mean(total, words).backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[~words].abs().max() == 0 and logits.grad[words].abs().min() > 0


def test_empty_batch_gives_zero():
    logits = torch.zeros(1, 2, 3, requires_grad=True)
    labels = torch.full((1, 2), IGNORE)
    loss = word_mean(cross_entropy(logits, labels), labels != IGNORE)
    loss.backward()
    assert loss.item() == 0 and logits.grad.abs().max() == 0
