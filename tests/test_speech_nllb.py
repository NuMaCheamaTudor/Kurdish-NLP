"""The MLX network: search logic with a tiny random model, and the real one if installed."""

import json
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core", reason="MLX runs on Apple Silicon only")

from kurdish_nlp.speech import checkpoints, nllb

ROOT = Path(__file__).resolve().parents[1]
MODEL = "nllb-200-distilled-600M-kurdish-8bit"
TINY = {"size": 16, "heads": 2, "inner": 32, "layers": 2, "inputs": 40, "outputs": 12}


@pytest.fixture(scope="module")
def network():
    mx.random.seed(3)
    model = nllb.Network(TINY)
    model.kept = mx.array([nllb.END, *range(5, 16)], mx.int32)
    mx.eval(model.parameters())
    return model


def log_probabilities(network, source, written, target):
    ids = mx.array([[nllb.END, target, *written]])
    scores, _ = network.decode(ids, network.encode(mx.array([source])))
    return scores[0] - mx.logsumexp(scores[0])


def test_decoding_step_by_step_equals_decoding_at_once(network):
    memory = network.encode(mx.array([[30, 7, 8, 2]]))
    ids = [2, 31, 6, 9, 5]
    at_once, _ = network.decode(mx.array([ids]), memory)
    _, past = network.decode(mx.array([ids[:2]]), memory)
    for i in ids[2:]:
        stepped, past = network.decode(mx.array([[i]]), memory, past)
    assert mx.abs(at_once - stepped).max().item() < 1e-4


def test_greedy_search_takes_the_best_subword_each_time(network):
    source = [30, 7, 8, 2]
    (found,) = nllb.generate(network, source, [31], beam=1, longest=6)
    kept, written = network.kept.tolist(), []
    for _ in range(6):
        best = kept[mx.argmax(log_probabilities(network, source, written, 31)).item()]
        if best == nllb.END:
            break
        written.append(best)
    assert found == written


@pytest.mark.parametrize("beam", [1, 4])
def test_search_finds_the_same_as_transformers(beam):
    """The published implementation is the reference, on tiny random models."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    config = transformers.M2M100Config(
        vocab_size=40, d_model=16, encoder_layers=2, decoder_layers=2, dropout=0.0,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32,
        decoder_ffn_dim=32, max_position_embeddings=64, scale_embedding=True,
        activation_function="relu", pad_token_id=nllb.PAD, eos_token_id=nllb.END,
        decoder_start_token_id=nllb.END,
    )  # fmt: skip
    lengths = set()
    for seed in range(4):
        torch.manual_seed(seed)
        reference = transformers.M2M100ForConditionalGeneration(config).eval()
        with torch.no_grad():
            for weight in reference.parameters():
                weight *= 6  # Fresh weights are so small that all subwords would tie.
            reference.lm_head.weight[nllb.END] *= 1.5
        weights = {
            new: mx.array(value.numpy())
            for old, value in reference.state_dict().items()
            if (new := checkpoints.renamed(old))
        }
        ours = nllb.Network(TINY | {"outputs": 40})
        weights |= {"kept": mx.arange(40), "output.weight": weights["shared.weight"]}
        ours.load_weights(list(weights.items()))
        for first in range(5, 25):
            source = [30, first, (first * 7) % 23 + 5, 9, 2]
            with torch.inference_mode():
                (expected,) = reference.generate(
                    torch.tensor([source]), forced_bos_token_id=31, num_beams=beam,
                    max_new_tokens=11, do_sample=False,
                ).tolist()  # fmt: skip
            expected = [n for n in expected[2:] if n not in (nllb.END, nllb.PAD)]
            (found,) = nllb.generate(ours, source, [31], beam=beam, longest=10)
            assert [n for n in found if n != nllb.PAD] == expected, (seed, first)
            lengths.add(len(expected))
    assert len(lengths) > 3  # Early, late and missing ends were all compared.


def test_languages_do_not_influence_each_other(network):
    source = [30, 7, 8, 9, 2]
    for beam in (1, 4):
        together = nllb.generate(network, source, [31, 32], beam=beam, longest=8)
        alone = [
            nllb.generate(network, source, [t], beam=beam, longest=8)[0]
            for t in (31, 32)
        ]
        assert together == alone


@pytest.mark.skipif(
    bool(checkpoints.missing(MODEL, ROOT)),
    reason="the translation model is not installed",
)
def test_the_real_model_translates_into_the_right_scripts():
    from kurdish_nlp.speech.engines import Nllb

    model = Nllb(checkpoints.directory(MODEL, ROOT), beam=4)
    found = model.translate(
        "The children are playing in the garden. It is warm.", "en", ("ckb", "kmr")
    )
    assert sum("\u0600" <= c <= "\u06ff" for c in found["ckb"]) > 15
    assert "zarok" in found["kmr"].lower()
    assert "⁇" not in " ".join(found.values())
    assert (
        model.translate("„Bună ziua” – a spus ea.", "ro", ("kmr",))["kmr"].count("⁇")
        == 0
    )
    assert (
        json.loads((checkpoints.directory(MODEL, ROOT) / "config.json").read_text())[
            "bits"
        ]
        == 8
    )
