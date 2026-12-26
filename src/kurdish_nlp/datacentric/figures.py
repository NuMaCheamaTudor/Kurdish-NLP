"""Figures of the data-centric study. Every value is also in a result table.

python -m kurdish_nlp.datacentric.figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kurdish_nlp.distillation.figures import _dots, _panels, _room
from kurdish_nlp.multitask.figures import MUTED

from .results import BOARDS, OUTPUT

M, D, N = "multitask/", "distillation/", "datacentric/"
EARLIER = {
    "released-v2": "Sorani NER v2 (released)",
    M + "single-ckb-ner": "Separate model, Adyan",
    M + "single-kmr-ner": "Separate model",
    M + "single-ckb-pos": "Separate model",
    M + "pos-donors-kmr": "Separate model",
    M + "joint": "Joint model",
    D + "kd-noise-aware": "Distilled, noise-aware",
    D + "kd-cross-task": "Distilled, cross-task",
    D + "kd-noise-aware-cross-task": "Distilled, both",
}
# name -> (reference line, panels, systems from top to bottom)
FIGURES = {
    "sorani-ner": (
        M + "joint",
        ("agackner", "karim3"),
        {
            **{k: EARLIER[k] for k in ("released-v2", M + "single-ckb-ner", M + "joint",
                                       D + "kd-noise-aware", D + "kd-noise-aware-cross-task")},
            N + "ner-original": "Karim, human labels",
            N + "ner-original-6": "6 passes",
            N + "ner-copies": "+ automatic copies",
            N + "ner-adyan": "+ Adyan, second head",
            N + "ner-kurmanji": "+ Kurmanji NER",
            N + "ner-text": "+ self-labelled text",
        },
    ),
    "kurmanji-pos": (
        M + "pos-donors-kmr",
        ("kmr-pos@ud", "morad2024"),
        {
            **{k: EARLIER[k] for k in (M + "pos-donors-kmr", M + "joint", D + "kd-cross-task",
                                       D + "kd-noise-aware-cross-task")},
            N + "pos-human": "New annotations",
            N + "pos-darbest": "+ Sorani, labels by an LLM",
            N + "pos-text": "+ self-labelled text",
            N + "pos-text-trust": "+ the same, trust weights",
        },
    ),
    "unified": (
        M + "joint",
        ("agackner", "karim3", "kmr-ner", "ckb-pos", "kmr-pos@ud", "morad2024"),
        {
            M + "joint": EARLIER[M + "joint"],
            D + "kd-noise-aware-cross-task": EARLIER[D + "kd-noise-aware-cross-task"],
            N + "unified": "New data, no teacher",
            N + "unified-cross": "+ cross-task teachers",
            N + "unified-cross-trust": "+ trust weights",
            N + "unified-all": "+ unlabelled text",
            N + "unified-all-6": "6 passes",
        },
    ),
}  # fmt: skip


def draw(result: dict, name: str):
    """One dot per system and data set. Each panel has its own scale."""
    baseline, boards, systems = FIGURES[name]
    boards = [b for b in boards if result["scores"].get(b)]
    present = {a for b in boards for a in result["scores"][b]}
    names = [n for n in systems if n in present][::-1]
    columns = min(len(boards), 3)
    rows = -(-len(boards) // columns)
    figure, axes = _panels(columns, rows, 9.2, (0.27 * len(names) + 1.1) * rows + 0.3)
    for one, board in zip(axes.flat, boards):
        arms = result["scores"][board]
        reference = 100 * arms[baseline]["mean"] if baseline in arms else None
        if reference is not None:
            one.axvline(reference, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
        shown = [] if reference is None else [reference]
        for y, arm in enumerate(names):
            if arm in arms:
                seeds = [100 * v for v in arms[arm]["seeds"].values()]
                shown += seeds
                _dots(one, y, seeds, reference)
        _room(one, shown)
        one.set_yticks(range(len(names)), [systems[n] for n in names])
        one.set_ylim(-0.6, len(names) - 0.4)
        title = BOARDS[board][1].replace(
            ", ", "\n", 1
        )  # Side by side they would touch.
        one.set_title(title, loc="left", fontsize=9.5, fontweight="bold")
    for one in list(axes.flat)[len(boards) :]:
        one.set_axis_off()
    line = systems[baseline].lower()
    figure.supxlabel(
        f"F1 or accuracy (%). Large dot: mean. Small dots: seeds. Dashed line: {line}",
        fontsize=9,
        color=MUTED,
    )
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    root = parser.parse_args().root
    result = json.loads((root / OUTPUT / "test.json").read_text("utf-8"))
    folder = root / OUTPUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for name in FIGURES:
        figure = draw(result, name)
        for kind in ("svg", "png"):
            path = folder / f"{name}.{kind}"
            figure.savefig(
                path, dpi=160, metadata={"Date": None} if kind == "svg" else None
            )
        print(folder / name)


if __name__ == "__main__":
    main()
