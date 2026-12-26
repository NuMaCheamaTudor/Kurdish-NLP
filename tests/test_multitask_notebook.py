"""The Colab notebooks must stay parseable, clean and consistent with the code."""

import ast
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# notebook -> configuration whose arms it names
NOTEBOOKS = {
    "multitask_colab.ipynb": "configs/multitask/experiments-v1.json",
    "distillation_colab.ipynb": "configs/distillation/controlled-noise-v1.json",
}


@pytest.fixture(params=NOTEBOOKS)
def notebook(request):
    path = ROOT / "notebooks" / request.param
    cells = json.loads(path.read_text("utf-8"))["cells"]
    return request.param, [c for c in cells if c["cell_type"] == "code"]


def text_of(cells) -> str:
    return "\n".join("".join(c["source"]) for c in cells)


def test_cells_parse_and_carry_no_output(notebook):
    for cell in notebook[1]:
        ast.parse("".join(cell["source"]))
        assert not cell["outputs"]


def test_every_module_script_file_and_arm_exists(notebook):
    name, cells = notebook
    text = text_of(cells)
    for module in set(re.findall(r'"-m", "(kurdish_nlp[\w.]*)"', text)):
        assert importlib.util.find_spec(module), module
    for path in re.findall(r'"((?:scripts|tests|configs)/[^"]+)"', text):
        assert (ROOT / path).is_file(), path
    config = json.loads((ROOT / NOTEBOOKS[name]).read_text())
    assert name.startswith("multitask") or f'CONFIG = "{NOTEBOOKS[name]}"' in text
    arms = ast.literal_eval(re.search(r"ARMS = (\[.*?\])", text)[1])
    assert set(arms) <= set(config["arms"])
    locked = json.loads((ROOT / "configs/corpora/releases.lock.json").read_text())
    releases = ast.literal_eval(re.search(r"RELEASES = (\[.*?\])", text)[1])
    assert set(releases) <= set(locked)


def test_code_is_pinned_and_test_data_is_never_evaluated(notebook):
    text = text_of(notebook[1])
    assert re.search(r'COMMIT = "[0-9a-f]{40}"', text)
    assert '"lock"' not in text and '"test"' not in text
