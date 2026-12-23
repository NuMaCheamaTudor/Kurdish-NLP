"""The Colab notebook must stay parseable, clean and consistent with the code."""

import ast
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS = json.loads((ROOT / "notebooks/multitask_colab.ipynb").read_text("utf-8"))[
    "cells"
]
CODE = ["".join(c["source"]) for c in CELLS if c["cell_type"] == "code"]


def test_cells_parse_and_carry_no_output():
    for source in CODE:
        ast.parse(source)
    assert all(not c["outputs"] for c in CELLS if c["cell_type"] == "code")


def test_every_module_script_and_arm_exists():
    text = "\n".join(CODE)
    for module in set(re.findall(r'"-m", "(kurdish_nlp[\w.]*)"', text)):
        assert importlib.util.find_spec(module), module
    for script in re.findall(r'run\("(scripts/[^"]+)"', text):
        assert (ROOT / script).is_file()
    config = json.loads((ROOT / "configs/multitask/experiments-v1.json").read_text())
    arms = ast.literal_eval(re.search(r"ARMS = (\[.*?\])", text)[1])
    assert set(arms) <= set(config["arms"])
    locked = json.loads((ROOT / "configs/corpora/releases.lock.json").read_text())
    assert set(ast.literal_eval(re.search(r"RELEASES = (\[.*?\])", text)[1])) <= set(
        locked
    )


def test_code_is_pinned_and_test_data_is_never_evaluated():
    text = "\n".join(CODE)
    assert re.search(r'COMMIT = "[0-9a-f]{40}"', text)
    assert '"lock"' not in text and '"test"' not in text
