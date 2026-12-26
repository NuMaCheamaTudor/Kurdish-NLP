"""Write notebooks/multitask_colab.ipynb, pinned to one pushed commit.

python scripts/build_multitask_notebook.py <commit>
"""

import json
import re
import sys
from pathlib import Path

CELLS = [
    (
        "markdown",
        """# Multitask training on a Colab GPU

Runs the arms of `configs/multitask/experiments-v1.json` on CUDA with float16 autocast.
Choose **Runtime > Change runtime type > T4 GPU** and run the cells in order.

- **Not yet run on a real GPU.** The notebook was checked for structure, and its commands
  were tested on CPU and Apple MPS. The preflight cell must pass before you train.
- Training uses development data only. Test evaluation is not part of this notebook.
- Do not mix devices within one comparison: runs from CUDA and MPS are not interchangeable.
- Kurmanji and POS arms need no upload. Arms with `ckb-ner` need `adyan.txt`; `joint` also
  needs the three Dataset V1 files `train.jsonl`, `dev.jsonl` and `test.jsonl`.""",
    ),
    ("markdown", "## 1. GPU, storage and code"),
    (
        "code",
        """import os
import shutil
import subprocess
import sys
from pathlib import Path

assert Path("/content").is_dir(), "Run this notebook in Google Colab."
print(subprocess.check_output(["nvidia-smi", "-L"], text=True))
assert shutil.disk_usage("/content").free > 25 * 1024**3, "25 GiB of free disk is needed."

from google.colab import drive

drive.mount("/content/drive")
DRIVE = Path("/content/drive/MyDrive/KurdishNLP/multitask-v1")
(DRIVE / "input").mkdir(parents=True, exist_ok=True)
(DRIVE / "output").mkdir(exist_ok=True)""",
    ),
    (
        "code",
        """COMMIT = "@COMMIT@"
REPO = Path("/content/Kurdish-NLP")
if not REPO.exists():
    url = "https://github.com/NuMaCheamaTudor/Kurdish-NLP.git"
    subprocess.run(["git", "clone", "--quiet", url, str(REPO)], check=True)
subprocess.run(["git", "checkout", "--quiet", COMMIT], cwd=REPO, check=True)
head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
assert head == COMMIT, head""",
    ),
    ("markdown", "## 2. Isolated Python 3.12 environment"),
    (
        "code",
        """VENV = Path("/content/multitask-venv")
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "uv"], check=True)
if not VENV.exists():
    subprocess.run(["uv", "venv", "--quiet", "--python", "3.12", str(VENV)], check=True)
PYTHON = str(VENV / "bin/python")
install = ["uv", "pip", "install", "--quiet", "--python", PYTHON]
subprocess.run([*install, "-e", ".[ner]", "scikit-learn==1.9.1"], cwd=REPO, check=True)
ENV = dict(os.environ, PYTHONPATH=str(REPO / "src"), TOKENIZERS_PARALLELISM="false")


def run(*arguments):
    subprocess.run([PYTHON, "-u", *arguments], cwd=REPO, env=ENV, check=True)


run("-c", "import torch; assert torch.cuda.is_available(); print(torch.__version__)")""",
    ),
    (
        "markdown",
        "## 3. Pinned data and encoder\n\nEvery file is checked against a tracked SHA-256.",
    ),
    (
        "code",
        """run("-m", "kurdish_nlp.corpora", "fetch")
RELEASES = ["kurmanji-ner-v1.0", "sorani-pos-v1.0", "kurmanji-pos-v2.1", "ud-donors-v1.0"]
missing = [r for r in RELEASES if not (REPO / "data/corpora/releases" / r).exists()]
if missing:
    run("-m", "kurdish_nlp.corpora", "build", *missing)
run("-m", "kurdish_nlp.corpora", "verify", *RELEASES)
run("scripts/ner_download_encoder.py")
ENV["HF_HUB_OFFLINE"] = "1\"""",
    ),
    (
        "code",
        """# Optional private inputs. A changed file fails its hash check when it is loaded.
adyan = DRIVE / "input/adyan.txt"
if adyan.is_file() and not (REPO / "data/ner/builds/sorani-ner-v2.0").exists():
    (REPO / "data/ner/raw").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(adyan, REPO / "data/ner/raw/adyan.txt")
    run("-m", "kurdish_nlp.ner.cli", "build")
    run("-m", "kurdish_nlp.ner.cli", "verify")
langid = REPO / "data/langid/builds/dataset-v1"
for name in ("train.jsonl", "dev.jsonl", "test.jsonl"):
    if (DRIVE / "input" / name).is_file():
        langid.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(DRIVE / "input" / name, langid / name)""",
    ),
    (
        "markdown",
        """## 4. Preflight

Checks the longest real batches, float16 against float32, peak memory and recovery after an
interruption. Stop here if it fails.""",
    ),
    (
        "code",
        """ARMS = ["single-kmr-ner"]
SEEDS = ["1729"]
for arm in ARMS:
    run("-m", "kurdish_nlp.multitask.preflight", arm, "--device", "cuda")""",
    ),
    (
        "markdown",
        """## 5. Training

State is saved to Drive every 600 updates. After a disconnect, run all cells again: finished
runs are skipped and an unfinished run continues from its last verified state.""",
    ),
    (
        "code",
        """output = REPO / "artifacts/multitask"
if not output.is_symlink():
    output.parent.mkdir(parents=True, exist_ok=True)
    assert not output.exists(), "Move the existing local output first."
    output.symlink_to(DRIVE / "output", target_is_directory=True)
run("-m", "kurdish_nlp.multitask", "run", *ARMS, "--seeds", *SEEDS, "--device", "cuda")""",
    ),
]


def write(source: list[tuple[str, str]], commit: str, name: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise SystemExit("Give a full 40-character commit hash")
    cells = []
    for number, (kind, text) in enumerate(source):
        cell = {
            "cell_type": kind,
            "id": f"cell-{number:02d}",
            "metadata": {},
            "source": text.replace("@COMMIT@", commit).splitlines(keepends=True),
        }
        if kind == "code":
            cell |= {"execution_count": None, "outputs": []}
        cells.append(cell)
    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path = Path(__file__).resolve().parents[1] / "notebooks" / name
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", "utf-8")
    print(path)


if __name__ == "__main__":
    write(CELLS, sys.argv[1], "multitask_colab.ipynb")
