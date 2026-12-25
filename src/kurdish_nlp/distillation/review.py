"""Blind human review of suspected label errors in the Sorani NER training data.

    python -m kurdish_nlp.distillation.review sample
    python -m kurdish_nlp.distillation.review score review-A.csv [review-B.csv]

``sample`` draws words at random from fixed strata and writes an offline form. The
form shows neither the corpus label nor anything about our models. The answers
stay in ``key.json``, which reviewers must not open. ``score`` joins both again.
Nothing here writes to a corpus. See docs/research/annotation-review-protocol.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded

from . import noise

OUTPUT = Path("artifacts/distillation/review")
ANSWERS = {
    "person": "کەس",
    "place": "شوێن",
    "organization": "ڕێکخراو",
    "other name": "ناوی تر",
    "not a name": "ناو نییە",
    "unsure": "دڵنیا نیم",
}
# Which answers agree with which group of corpus labels.
AGREES = {"PER": {"person"}, "LOC": {"place"}, "ORG": {"organization"},
          "none": {"not a name", "other name"}}  # fmt: skip
LOW = 0.5
# stratum -> (label groups, low trust or not, number of words to review)
STRATA = {
    "person, doubted": ("PER", True, 100),
    "person, trusted": ("PER", False, 100),
    "place": ("LOC", None, 50),
    "organization": ("ORG", None, 50),
    "unlabelled, doubted": ("none", True, 50),
    "unlabelled, trusted": ("none", False, 50),
}


def strata(rows: list[dict], trust: np.ndarray, labels) -> dict[str, list[tuple]]:
    """(record, word) positions per stratum. Words without letters are left out."""
    given, position = noise.given_groups(rows, labels), 0
    result: dict[str, list[tuple]] = {name: [] for name in STRATA}
    for i, row in enumerate(rows):
        for j, token in enumerate(row["tokens"]):
            group, low = given[position], trust[position] < LOW
            position += 1
            if group < 0 or not any(c.isalpha() for c in token):
                continue
            for name, (wanted, doubted, _) in STRATA.items():
                if noise.GROUPS[group] == wanted and doubted in (None, low):
                    result[name].append((i, j))
    return result


def draw(rows: list[dict], trust, labels, seed: int = 1729) -> tuple[list, dict]:
    """A simple random sample of each stratum, shuffled together."""
    rng, found = np.random.default_rng(seed), strata(rows, trust, labels)
    chosen = []
    for name, places in found.items():
        size = min(STRATA[name][2], len(places))
        picks = rng.choice(len(places), size, replace=False)
        chosen += [(name, *places[k]) for k in sorted(picks)]
    items, answers = [], {}
    for number, k in enumerate(rng.permutation(len(chosen)), 1):
        name, i, j = chosen[k]
        item = f"{number:03d}"
        items.append({"item": item, "before": " ".join(rows[i]["tokens"][:j]),
                      "word": rows[i]["tokens"][j],
                      "after": " ".join(rows[i]["tokens"][j + 1 :])})  # fmt: skip
        answers[item] = {"stratum": name, "record": rows[i]["id"], "word": j,
                         "label": rows[i]["labels"][j]}  # fmt: skip
    sizes = {n: len(p) for n, p in found.items()}
    return items, {"seed": seed, "stratum_sizes": sizes, "items": answers}


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Sorani name review</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font:16px/1.5 system-ui,sans-serif;max-width:44rem;margin:2rem auto;padding:0 1rem;color:#191919}
.text{font-size:1.5rem;line-height:2.1;direction:rtl;text-align:right;border:1px solid #ccc;border-radius:8px;padding:1rem;min-height:8rem}
mark{background:#ffe08a;padding:.1em .25em;border-radius:4px}
.answers{display:grid;grid-template-columns:repeat(auto-fit,minmax(12rem,1fr));gap:.5rem;margin:1rem 0}
button{font:inherit;padding:.6rem;border:1px solid #888;border-radius:8px;background:#fff;color:inherit;cursor:pointer}
button[aria-pressed=true]{background:#1a5fb4;border-color:#1a5fb4;color:#fff}
.row{display:flex;gap:.5rem;align-items:center;flex-wrap:wrap}.row span{margin-inline:auto}
input{font:inherit;padding:.5rem;width:100%;box-sizing:border-box}
</style>
<h1>Is the marked word part of a name?</h1>
<p>Judge the word <em>in this sentence</em>. If it belongs to a longer name, answer for the whole name.
Keys 1 to 6 answer, arrow keys move. Answers are kept in this browser until you save the file.</p>
<label>Your code (not your name): <input id="who" maxlength="20" autocomplete="off"></label>
<p class="text" id="text"></p>
<div class="answers" id="answers"></div>
<label>Comment (optional): <input id="note" maxlength="300" dir="auto"></label>
<p class="row"><button id="back">Back</button><span id="state" role="status"></span><button id="next">Next</button></p>
<p><button id="save">Save answers as CSV</button></p>
<script>
const items=__ITEMS__, answers=__ANSWERS__, store="sorani-review-__SEED__";
const $=id=>document.getElementById(id); let at=0, kept=JSON.parse(localStorage.getItem(store)||"{}");
const keep=()=>localStorage.setItem(store,JSON.stringify(kept));
const mine=()=>kept[items[at].item]??={answer:"",note:""};
const buttons=Object.entries(answers).map(([name,native],i)=>{const b=document.createElement("button");
 b.textContent=`${i+1}. ${name} · ${native}`; b.onclick=()=>{mine().answer=name;keep();show()}; $("answers").append(b); return [name,b]});
function show(){const x=items[at], m=document.createElement("mark"); m.textContent=x.word;
 $("text").replaceChildren(x.before+" ",m," "+x.after); $("note").value=mine().note;
 for(const [n,b] of buttons) b.setAttribute("aria-pressed",mine().answer===n);
 $("state").textContent=`${at+1} of ${items.length}, ${items.filter(i=>kept[i.item]?.answer).length} answered`;
 $("back").disabled=at===0; $("next").disabled=at===items.length-1}
const move=d=>{at=Math.min(items.length-1,Math.max(0,at+d));show()};
$("back").onclick=()=>move(-1); $("next").onclick=()=>move(1);
$("note").oninput=e=>{mine().note=e.target.value;keep()};
$("who").value=kept.who||""; $("who").oninput=e=>{kept.who=e.target.value;keep()};
addEventListener("keydown",e=>{if(e.target.tagName==="INPUT"||e.ctrlKey||e.metaKey||e.altKey)return;
 if(e.key==="ArrowRight")move(1); else if(e.key==="ArrowLeft")move(-1);
 else if(buttons[+e.key-1]) buttons[+e.key-1][1].click()});
$("save").onclick=()=>{const q=s=>`"${String(s).replaceAll('"','""')}"`;
 const lines=["item,answer,comment",...items.map(i=>{const k=kept[i.item]||{};return [i.item,k.answer||"",k.note||""].map(q).join(",")})];
 const a=document.createElement("a"); a.href=URL.createObjectURL(new Blob(["\\ufeff"+lines.join("\\n")],{type:"text/csv"}));
 a.download=`review-${(kept.who||"reviewer").replace(/[^\\w-]/g,"_")}.csv`; a.click()};
show();
</script></html>
"""


def form(items: list[dict], seed: int) -> str:
    def embedded(value) -> str:  # Text must not be able to close the script element.
        return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")

    return (
        PAGE.replace("__SEED__", str(seed))
        .replace("__ANSWERS__", embedded(ANSWERS))
        .replace("__ITEMS__", embedded(items))
    )


def wilson(hits: int, total: int, z: float = 1.96) -> dict:
    if not total:
        return {"share": None, "low": None, "high": None, "hits": 0, "total": 0}
    p, d = hits / total, 1 + z * z / total
    middle = (p + z * z / (2 * total)) / d
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / d
    return {
        "share": p,
        "low": middle - half,
        "high": middle + half,
        "hits": hits,
        "total": total,
    }


def kappa(left: list[str], right: list[str]) -> float | None:
    """Cohen's kappa of two reviewers over the items that both answered."""
    n = len(left)
    if not n:
        return None
    observed = sum(a == b for a, b in zip(left, right, strict=True)) / n
    a, b = Counter(left), Counter(right)
    chance = sum(a[k] * b[k] for k in a) / n**2
    return 1.0 if chance == 1 else (observed - chance) / (1 - chance)


def read_answers(path: Path, known: set[str]) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = {
            r["item"].strip().zfill(3): r["answer"].strip()
            for r in csv.DictReader(stream)
        }
    unknown = set(rows) - known or {a for a in rows.values() if a and a not in ANSWERS}
    if unknown:
        raise ValueError(f"{path.name}: unknown items or answers {sorted(unknown)[:5]}")
    return {k: v for k, v in rows.items() if v}


def score(answers: list[dict[str, str]], secret: dict) -> dict:
    """Label error rates. With two reviewers, only their shared answers count.

    Items that a reviewer is unsure about, or that two reviewers answer
    differently, are counted apart. They are never decided by a model.
    """
    items = secret["items"]
    shared = set.intersection(*(set(a) for a in answers))
    open_items, wrong, seen = Counter(), defaultdict(int), defaultdict(int)
    for item in shared:
        given = {a[item] for a in answers}
        stratum = items[item]["stratum"]
        if "unsure" in given:
            open_items["unsure"] += 1
        elif len(given) > 1:
            open_items["reviewers differ"] += 1
        else:
            seen[stratum] += 1
            wrong[stratum] += given.pop() not in AGREES[STRATA[stratum][0]]
    sizes = secret["stratum_sizes"]
    rates = {s: wilson(wrong[s], seen[s]) for s in STRATA}
    result = {
        "reviewers": len(answers),
        "items_answered_by_all": len(shared),
        "undecided": dict(open_items),
        "wrong_labels_by_stratum": rates,
    }
    doubted, trusted = (rates[f"person, {x}"]["share"] for x in ("doubted", "trusted"))
    if doubted is not None and trusted is not None:
        a, b = (sizes[f"person, {x}"] for x in ("doubted", "trusted"))
        bad = doubted * a + trusted * b
        result["person_labels"] = {
            "estimated_share_wrong": bad / (a + b),
            "share_of_wrong_labels_that_the_trust_rule_finds": doubted * a / bad
            if bad
            else None,
            "share_of_doubted_labels_that_are_wrong": doubted,
        }
    if len(answers) == 2:
        pairs = [(answers[0][i], answers[1][i]) for i in sorted(shared)]
        result["cohens_kappa"] = kappa([a for a, _ in pairs], [b for _, b in pairs])
    return result


def sample(root: Path, output: Path) -> dict:
    from kurdish_nlp.multitask import experiment as study
    from kurdish_nlp.multitask.tasks import HEADS

    from . import experiment

    config = experiment.load_config(
        root, Path("configs/distillation/experiments-v1.json")
    )
    resolved = experiment.resolve(root, config, "kd-noise-aware", 1729)
    train = {"ckb-ner": resolved["train"]["ckb-ner"]}
    rows = study.training_rows(root, train)["ckb-ner"]
    arrays = experiment.targets(root, "ckb-ner", rows, resolved["distill"], "auto")
    trust = 1 - np.concatenate([a["referee"] for a in arrays])
    items, secret = draw(rows, trust, HEADS["ner_ckb"])
    output.mkdir(parents=True, exist_ok=True)
    if (output / "key.json").exists():
        raise FileExistsError(
            "A sample exists. A new one would not match finished reviews"
        )
    (output / "review-form.html").write_text(form(items, secret["seed"]), "utf-8")
    (output / "key.json").write_bytes(encoded(secret))
    return secret["stratum_sizes"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("sample", "score"))
    parser.add_argument("reviews", nargs="*", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    folder = args.root / OUTPUT
    if args.command == "sample":
        print(json.dumps(sample(args.root, folder), indent=1))
        return
    if len(args.reviews) not in (1, 2):
        parser.error("Give one or two completed review files.")
    secret = json.loads((folder / "key.json").read_text("utf-8"))
    answers = [read_answers(p, set(secret["items"])) for p in args.reviews]
    result = score(answers, secret)
    (folder / "result.json").write_bytes(encoded(result))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
