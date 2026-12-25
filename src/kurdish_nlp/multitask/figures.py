"""Static thesis figures. Every plotted value also appears in the result tables."""

from __future__ import annotations

from pathlib import Path

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# Colour-blind-safe pair; a fixed meaning within each figure.
FIRST, SECOND = "#257de0", "#f47230"
# The same names as in the Studio (apps/web/src/features/benchmarks/systems.ts).
POS_ARMS = {
    "single-kmr-pos": "Kurmanji only",
    "pos-donors": "Persian + Turkish",
    "pos-donors-kmr": "Persian + Turkish + Kurmanji",
    "pos-ckb-kmr": "Sorani + Kurmanji",
    "pos-shared": "All four POS corpora",
    "pos-shared-latin": "All four, Sorani romanized",
    "joint": "Joint, all tasks",
}
NER_SYSTEMS = {
    "lexicon": "Lexicon",
    "linear": "Linear",
    "released-v2": "Sorani NER v2, all data",
    "single-ckb-ner": "Single task",
    "ner-shared": "Shared, both NER tasks",
    "joint": "Joint, all tasks",
}


def system_name(identifier: str) -> str:
    """Readable form of the system names that ``external`` writes."""
    system, _, pool = identifier.partition(":")
    if pool:
        return NER_SYSTEMS[system] + (", all data" if pool.endswith("-full") else "")
    arm, _, seed = identifier.rpartition("-s")
    if seed.isdigit():
        return f"{NER_SYSTEMS.get(arm, arm)}, seed {seed}"
    return NER_SYSTEMS.get(identifier, identifier)


def _axes(width: float, height: float):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
         "xtick.color": MUTED, "ytick.color": INK, "svg.hashsalt": "kurdish-nlp"}
    )  # fmt: skip
    figure, axes = plt.subplots(figsize=(width, height), layout="constrained")
    for side in ("top", "right", "left", "bottom"):
        axes.spines[side].set_visible(False)
    axes.tick_params(length=0)
    axes.set_axisbelow(True)
    return figure, axes


def _title(axes, title: str) -> None:
    axes.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=10)


def differences(result: dict):
    """The four registered comparisons, with paired bootstrap intervals and seeds."""
    from .results import NAMES

    rows = result["primary"][::-1]
    figure, axes = _axes(6.4, 0.55 * len(rows) + 1.3)
    axes.axvline(0, color=MUTED, linewidth=1)
    for y, r in enumerate(rows):
        axes.plot([100 * r["low"], 100 * r["high"]], [y, y], color=FIRST, linewidth=2)
        axes.scatter([100 * d for d in r["difference_by_seed"]], [y - 0.24] * len(r["seeds"]),
                     s=12, color=MUTED, linewidths=0)  # fmt: skip
        axes.scatter(
            100 * r["difference"],
            y,
            s=52,
            color=FIRST,
            edgecolor="white",
            linewidth=2,
            zorder=3,
        )
        axes.annotate(f"{100 * r['difference']:+.2f}", (100 * r["difference"], y),
                      xytext=(0, 7), textcoords="offset points", ha="center")  # fmt: skip
    axes.set_yticks(range(len(rows)), [NAMES[r["task"]] for r in rows])
    axes.set_ylim(-0.6, len(rows) - 0.4)
    axes.xaxis.grid(True, color=GRID, linewidth=0.8)
    axes.set_xlabel(
        "Points: joint model minus separate model. Small dots: single seeds"
    )
    _title(
        axes, f"One joint model compared with separate models ({result['split']} data)"
    )
    return figure


def learning_curve(result: dict):
    """Kurmanji NER by training size, from two starting encoders."""
    scores = result["scores"].get("kmr-ner", {})
    sizes = {
        100: "kmr-ner-100",
        500: "kmr-ner-500",
        2000: "kmr-ner-2000",
        6223: "kmr-ner",
    }
    figure, axes = _axes(6.4, 3.6)
    curves = []
    for label, suffix, color in (
        ("From Sorani NER v2", "-from-v2", FIRST),
        ("From XLM-R", "", SECOND),
    ):
        points = {}
        for size, stem in sizes.items():
            arm = "single-kmr-ner" if stem + suffix == "kmr-ner" else stem + suffix
            if arm in scores:
                points[size] = (100 * scores[arm]["mean"], scores[arm]["seeds"])
        if points:
            curves.append((label, color, points))
    for label, color, points in curves:
        axes.plot(list(points), [mean for mean, _ in points.values()], color=color, linewidth=2,
                  marker="o", markersize=8, markeredgecolor="white", markeredgewidth=2, label=label)  # fmt: skip
        for size, (mean, seeds) in points.items():
            axes.scatter(
                [size] * len(seeds),
                [100 * v for v in seeds.values()],
                s=8,
                color=color,
                alpha=0.5,
            )
            # The label goes on the side away from the other curve.
            others = [p[size][0] for _, _, p in curves if p is not points and size in p]
            above = all(mean >= other for other in others)
            axes.annotate(f"{mean:.1f}", (size, mean), xytext=(0, 9 if above else -15),
                          textcoords="offset points", ha="center")  # fmt: skip
    axes.set_xscale("log")
    axes.set_xticks(list(sizes), [f"{n:,}" for n in sizes])
    axes.minorticks_off()
    axes.margins(x=0.08, y=0.15)
    axes.yaxis.grid(True, color=GRID, linewidth=0.8)
    axes.set_xlabel("Kurmanji training sentences (log scale)")
    axes.set_ylabel("Micro entity F1 (%)")
    axes.legend(frameon=False, loc="lower right")
    _title(axes, f"Kurmanji NER by training size ({result['split']} data)")
    return figure


def kurmanji_pos(result: dict):
    """All arms on the UD part, with seeds."""
    scores = result["scores"].get("kmr-pos@ud", {})
    rows = sorted(((v["mean"], a, v["seeds"]) for a, v in scores.items()))
    figure, axes = _axes(6.4, 0.38 * len(rows) + 1.2)
    for y, (mean, _, seeds) in enumerate(rows):
        axes.barh(y, 100 * mean, height=0.55, color=FIRST)
        axes.scatter(
            [100 * v for v in seeds.values()],
            [y] * len(seeds),
            s=9,
            color=INK,
            zorder=3,
        )
        axes.annotate(f"{100 * mean:.1f}", (100 * max(seeds.values()), y), xytext=(8, 0),
                      textcoords="offset points", va="center")  # fmt: skip
    axes.set_yticks(range(len(rows)), [POS_ARMS.get(arm, arm) for _, arm, _ in rows])
    axes.set_xlim(0, 100)
    axes.xaxis.grid(True, color=GRID, linewidth=0.8)
    axes.set_xlabel("Accuracy (%). Bars: mean. Dots: single seeds")
    _title(axes, f"Kurmanji POS on UD by training data ({result['split']} data)")
    return figure


def external(result: dict):
    """The same systems on Adyan's own labels and on human labels."""
    rows = sorted(
        result["external"].items(), key=lambda kv: kv[1]["agackner"]["headline"]
    )
    figure, axes = _axes(6.4, 0.34 * len(rows) + 1.6)
    for y, (_, v) in enumerate(rows):
        human, silver = (
            100 * v[k]["headline"] for k in ("agackner", "adyan_test_three_types")
        )
        axes.plot([human, silver], [y, y], color=GRID, linewidth=2, zorder=1)
        for x, color, name in ((human, FIRST, "AgaCKNER (human labels)"),
                               (silver, SECOND, "Adyan test (lexicon labels)")):  # fmt: skip
            axes.scatter(x, y, s=52, color=color, edgecolor="white", linewidth=2, zorder=3,
                         label=name if y == 0 else None)  # fmt: skip
            axes.annotate(f"{x:.1f}", (x, y), xytext=(-9 if x == human else 9, 0),
                          textcoords="offset points", va="center",
                          ha="right" if x == human else "left")  # fmt: skip
    axes.set_yticks(range(len(rows)), [system_name(name) for name, _ in rows])
    scores = [
        100 * v[k]["headline"]
        for _, v in rows
        for k in ("agackner", "adyan_test_three_types")
    ]
    axes.set_xlim(min(scores) - 12, max(scores) + 8)  # Room for the value labels.
    axes.xaxis.grid(True, color=GRID, linewidth=0.8)
    axes.set_xlabel("Micro F1 on PER, LOC and ORG (%)")
    figure.legend(frameon=False, loc="outside lower center", ncols=2)
    _title(axes, "Sorani NER: lexicon labels and human labels")
    return figure


def draw(result: dict, directory: Path) -> list[str]:
    import matplotlib.pyplot as plt

    plan = {
        "joint-vs-single": (differences, bool(result["primary"])),
        "kurmanji-ner-learning-curve": (learning_curve, "kmr-ner-100" in result["scores"].get("kmr-ner", {})),
        "kurmanji-pos-arms": (kurmanji_pos, bool(result["scores"].get("kmr-pos@ud"))),
        "sorani-ner-external": (external, bool(result["external"])),
    }  # fmt: skip
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for name, (make, ready) in plan.items():
        if not ready:
            continue
        figure = make(result)
        stem = f"{name}-{result['split']}"
        figure.savefig(directory / f"{stem}.svg", metadata={"Date": None})
        figure.savefig(directory / f"{stem}.png", dpi=200)
        plt.close(figure)
        written.append(stem)
    return written
