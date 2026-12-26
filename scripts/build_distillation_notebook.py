"""Write notebooks/distillation_colab.ipynb, pinned to one pushed commit.

python scripts/build_distillation_notebook.py <commit>

Code, environment and data cells are those of the multitask notebook.
"""

import sys

from build_multitask_notebook import CELLS as SHARED
from build_multitask_notebook import write

TITLE = (
    "markdown",
    """# Distillation on a Colab GPU

Trains students of the distillation study on CUDA with float16 autocast.
Choose **Runtime > Change runtime type > T4 GPU** and run the cells in order.

- **Not yet run on a real GPU.** The published results come from Apple MPS. The preflight must pass
  before you train.
- Do not mix devices within one comparison. For a comparison on CUDA, also train the joint model
  without teachers there, with the multitask notebook.
- Development data only. Test evaluation is not part of this notebook.
- The four teachers are not public. Copy their run folders (`model.safetensors` and `run.json`) to
  `KurdishNLP/multitask-v1/output/runs/` on your Drive. Their hashes are checked.
- Main arms need `adyan.txt` and the three Dataset V1 files, as in the multitask notebook. The
  controlled experiment needs neither.""",
)
OWN = [
    (
        "markdown",
        """## 4. Teachers and preflight

Checks every teacher against `configs/distillation/teachers-v1.lock.json`, the numerical tests of
the losses, and the longest real batches in float16 and float32. Stop here if a check fails.""",
    ),
    (
        "code",
        """for name, folder in (("multitask", DRIVE / "output"), ("distillation", DRIVE.parent / "distillation-v1")):
    folder.mkdir(parents=True, exist_ok=True)
    link = REPO / "artifacts" / name
    if not link.is_symlink():
        link.parent.mkdir(parents=True, exist_ok=True)
        assert not link.exists(), f"Move the existing {link} first."
        link.symlink_to(folder, target_is_directory=True)

import hashlib
import json

lock = json.loads((REPO / "configs/distillation/teachers-v1.lock.json").read_text())
wanted = {t["run"]: t["model_sha256"] for t in lock["teachers"].values()}
# The weak clean model of the controlled experiment.
selection = json.loads((REPO / "configs/multitask/selection-v1.lock.json").read_text())
wanted["kmr-ner-100-s1729"] = selection["runs"]["kmr-ner-100-s1729"]["model_sha256"]
for name, digest in wanted.items():
    path = DRIVE / "output/runs" / name / "model.safetensors"
    assert path.is_file(), f"Copy the run folder {name} to {path.parent.parent}"
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == digest, name
    print("OK", name)

subprocess.run(["uv", "pip", "install", "--quiet", "--python", PYTHON, "pytest"], check=True)
run("-m", "pytest", "-q", "tests/test_distillation_losses.py", "tests/test_distillation.py")
run("-m", "kurdish_nlp.multitask.preflight", "single-kmr-ner", "--device", "cuda")""",
    ),
    (
        "markdown",
        """## 5. Training

Start with the controlled experiment, whose data are public. State is saved to Drive every 600
updates. After a disconnect, run all cells again: finished runs are skipped.""",
    ),
    (
        "code",
        """CONFIG = "configs/distillation/controlled-noise-v1.json"  # or experiments-v1, ablations-v1, combined-v1
ARMS = ["sys-ce", "sys-kd", "sys-trust-referee"]
SEEDS = ["1729"]
run("-m", "kurdish_nlp.distillation", "run", *ARMS, "--config", CONFIG, "--seeds", *SEEDS, "--device", "cuda")""",
    ),
]
FIRST = next(i for i, (_, text) in enumerate(SHARED) if text.startswith("## 4."))

if __name__ == "__main__":
    write([TITLE, *SHARED[1:FIRST], *OWN], sys.argv[1], "distillation_colab.ipynb")
