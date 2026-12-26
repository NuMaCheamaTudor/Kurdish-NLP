"""Figures of the distillation study. Every value is also in a result table.

python -m kurdish_nlp.distillation.figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from kurdish_nlp.multitask.figures import FIRST, GRID, INK, MUTED

from .results import BOARDS, OUTPUT

SYSTEMS = {
    "specialist": "Separate models",
    "joint": "Joint, no teacher",
    "joint-10-passes": "Joint, no teacher, 10 passes",
    "kd": "Four teachers",
    "kd-confidence": "Confidence-weighted",
    "kd-noise-aware": "Noise-aware",
    "kd-cross-task": "Cross-task teachers",
    "kd-noise-aware-cross-task": "Noise-aware and cross-task",
}
PANELS = ("agackner", "ckb-ner", "kmr-ner", "ckb-pos", "kmr-pos@ud", "morad2024")
METHODS = {
    "ce": "Cross-entropy",
    "gce": "Robust loss",
    "kd": "Teacher",
    "kd-confidence": "Teacher, confidence-weighted",
    "trust": "Trust weights",
    "trust-referee": "Trust weights, referee",
    "trust-referee-gce": "Trust, referee, robust loss",
}
RATES = {
    "false_person": "Ordinary words\ncalled a person (%)",
    "missing": "Entities\nmissed (%)",
}


def _panels(columns: int, rows: int, width: float, height: float, sharey: bool = True):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
         "ytick.color": INK, "svg.hashsalt": "kurdish-nlp"}
    )  # fmt: skip
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(width, height),
        layout="constrained",
        sharey=sharey,
        squeeze=False,
    )
    for one in axes.flat:
        for side in ("top", "right", "left", "bottom"):
            one.spines[side].set_visible(False)
        one.tick_params(length=0)
        one.set_axisbelow(True)
        one.xaxis.grid(True, color=GRID, linewidth=0.8)
    return figure, axes


def _dots(axes, y: float, seeds: list[float], reference: float | None = None) -> None:
    mean = float(np.mean(seeds))
    if len(seeds) > 1:
        axes.scatter(seeds, [y - 0.27] * len(seeds), s=9, color=MUTED, linewidths=0)
    axes.scatter(mean, y, s=52, color=FIRST, edgecolor="white", linewidth=2, zorder=3)
    side = -1 if reference is not None and mean < reference else 1
    axes.annotate(f"{mean:.1f}", (mean, y), xytext=(8 * side, 0), textcoords="offset points",
                  va="center", ha="left" if side > 0 else "right")  # fmt: skip


def _room(axes, values: list[float], share: float = 0.22) -> None:
    from matplotlib.ticker import MaxNLocator

    low, high = min(values), max(values)
    space = max(high - low, 1) * share
    axes.set_xlim(low - space, high + space)
    axes.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))


def students(result: dict):
    """Every system on every data set. Each panel has its own scale."""
    panels = [p for p in PANELS if result["scores"].get(p)]
    present = {a for p in panels for a in result["scores"][p]}
    names = [n for n in SYSTEMS if n in present or n == "specialist"][::-1]
    columns = 2 if len(panels) == 4 else 3
    figure, axes = _panels(
        columns, -(-len(panels) // columns), 9.2, 2.9 * -(-len(panels) // columns)
    )
    for one, board in zip(axes.flat, panels):
        arms = result["scores"][board]
        special = next((a for a in arms if a.startswith(("single-", "pos-"))), None)
        reference = 100 * arms["joint"]["mean"]
        one.axvline(reference, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
        shown = [reference]
        for y, name in enumerate(names):
            value = arms.get(special if name == "specialist" else name)
            if value:
                seeds = [100 * v for v in value["seeds"].values()]
                shown += seeds
                _dots(one, y, seeds, reference)
        _room(one, shown)
        one.set_yticks(range(len(names)), [SYSTEMS[n] for n in names])
        one.set_ylim(-0.6, len(names) - 0.4)
        one.set_title(
            BOARDS[board].replace(" (", "\n("),
            loc="left",
            fontsize=9.5,
            fontweight="bold",
        )
    for one in list(axes.flat)[len(panels) :]:
        one.set_axis_off()
    figure.supxlabel(
        "F1 or accuracy (%). Large dot: mean. Small dots: seeds. Dashed line: joint model without teacher",
        fontsize=9,
        color=MUTED,
    )
    return figure


def controlled(report: dict):
    """Clean F1 and repeated errors after training on systematically wrong labels."""
    arms = report["arms"]
    names = [m for m in METHODS if f"sys-{m}" in arms][::-1]
    figure, axes = _panels(3, 1, 9.2, 0.42 * len(names) + 1.5)
    clean = arms["single-kmr-ner"]["seeds"].values()

    def rate(run: dict, kind: str) -> float:
        return 100 * run["errors"][f"{kind}/damaged"]["rate"]

    columns = [("F1 on clean labels (%)", lambda r: 100 * r["f1"])]
    columns += [(title, lambda r, k=kind: rate(r, k)) for kind, title in RATES.items()]
    for one, (title, read) in zip(axes[0], columns, strict=True):
        target = float(np.mean([read(r) for r in clean]))
        one.axvline(target, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
        shown = [target]
        for y, name in enumerate(names):
            seeds = [read(r) for r in arms[f"sys-{name}"]["seeds"].values()]
            shown += seeds
            _dots(one, y, seeds, target)
        _room(one, shown, 0.24)
        one.set_title(title, loc="left", fontsize=9.5, fontweight="bold")
        one.set_yticks(range(len(names)), [METHODS[n] for n in names])
        one.set_ylim(-0.6, len(names) - 0.4)
    figure.supxlabel(
        "Kurmanji NER, development data. Error rates on damaged words. Dashed line: trained on undamaged labels",
        fontsize=9,
        color=MUTED,
    )
    return figure


def draw(root: Path) -> list[str]:
    import matplotlib.pyplot as plt

    folder, written = root / OUTPUT, []
    plan = {
        "students-dev": (students, "dev.json"),
        "students-test": (students, "test.json"),
        "controlled-noise": (controlled, "controlled-noise.json"),
    }
    for name, (make, source) in plan.items():
        if not (folder / source).is_file():
            continue
        figure = make(json.loads((folder / source).read_text("utf-8")))
        (folder / "figures").mkdir(exist_ok=True)
        figure.savefig(folder / f"figures/{name}.svg", metadata={"Date": None})
        figure.savefig(folder / f"figures/{name}.png", dpi=200)
        plt.close(figure)
        written.append(name)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    print(json.dumps(draw(parser.parse_args().root)))


if __name__ == "__main__":
    main()
