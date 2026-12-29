"""Blind rating of the Kurdish translations by native speakers.

    python -m kurdish_nlp.speech.human sample
    python -m kurdish_nlp.speech.human score ckb ratings-A.csv [ratings-B.csv]

``sample`` writes one offline form per dialect. It shows an English sentence with two
translations, ours and the human reference, in random order and without a label. The
order stays in ``key.json``, which raters must not open.
See docs/research/translation-rating-protocol.md.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from kurdish_nlp.corpora.releases import encoded

from . import data
from .benchmark import RUNS, config, order

OUTPUT = Path("artifacts/speech/rating")
COUNT = 50
ASPECTS = ("meaning", "fluency")
DIALECTS = {"ckb": ("Sorani", "rtl"), "kmr": ("Kurmanji", "ltr")}


def draw(
    records: list[dict], found: list[dict], target: str, seed: int
) -> tuple[list, dict]:
    """Seeded sample. Whether A or B is ours is decided by a hash per sentence."""
    system = {f["id"]: f[f"en-{target}"] for f in found}
    chosen = sorted(records, key=lambda r: order(seed, f"rate-{target}-{r['id']}"))
    items, key = [], {}
    for number, record in enumerate(chosen[:COUNT], 1):
        item = f"{number:02d}"
        texts = {"system": system[record["id"]], "reference": record[target]}
        first = order(seed, f"side-{target}-{record['id']}")[0] % 2
        sides = ("system", "reference") if first else ("reference", "system")
        items.append({"item": item, "source": record["en"], **{s: texts[n] for s, n in zip("AB", sides, strict=True)}})  # fmt: skip
        key[item] = {"record": record["id"], "A": sides[0], "B": sides[1]}
    return items, key


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><title>__NAME__ translation rating</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font:16px/1.5 system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;color:#191919}
.box{border:1px solid #ccc;border-radius:8px;padding:1rem;margin:1rem 0}
.box p{font-size:1.35rem;line-height:1.8;margin:.2rem 0 1rem}
fieldset{border:0;padding:0;margin:.4rem 0}legend{float:left;width:6rem;padding:.35rem 0}
button{font:inherit;padding:.35rem .8rem;border:1px solid #888;border-radius:8px;background:#fff;color:inherit;cursor:pointer}
button[aria-pressed=true]{background:#1a5fb4;border-color:#1a5fb4;color:#fff}
.row{display:flex;gap:.5rem;align-items:center}.row span{margin-inline:auto}
input{font:inherit;padding:.5rem;width:100%;box-sizing:border-box}
</style>
<h1>How good are these __NAME__ translations?</h1>
<p><b>Meaning</b>: 5 all of it, 4 almost all, 3 most, 2 little, 1 nothing or something wrong.
<b>Fluency</b>: 5 a native speaker would write this, 3 clearly odd but readable, 1 unreadable.
Rate both translations, each for itself. Spelling variants of the dialect are not mistakes.</p>
<label>Your code (not your name): <input id="who" maxlength="20" autocomplete="off"></label>
<p id="source" lang="en"></p><div id="texts"></div>
<label>Comment (optional): <input id="note" maxlength="300" dir="auto"></label>
<p class="row"><button id="back">Back</button><span id="state" role="status"></span><button id="next">Next</button></p>
<p><button id="save">Save ratings as CSV</button></p>
<script>
const items=__ITEMS__, store="rating-__TARGET__-__SEED__", fields=["A","B"].flatMap(s=>["meaning","fluency"].map(a=>s+" "+a));
const $=id=>document.getElementById(id); let at=0, kept=JSON.parse(localStorage.getItem(store)||"{}");
const keep=()=>localStorage.setItem(store,JSON.stringify(kept)), mine=()=>kept[items[at].item]??={};
const full=i=>fields.every(f=>kept[i.item]?.[f]);
function show(){const x=items[at]; $("source").textContent=x.source; $("note").value=mine().note||"";
 $("texts").replaceChildren(...["A","B"].map(side=>{const box=document.createElement("div"),p=document.createElement("p");
  box.className="box"; p.lang="__TARGET__"; p.dir="__DIR__"; p.textContent=x[side]; box.append(p);
  for(const aspect of ["meaning","fluency"]){const set=document.createElement("fieldset"),name=document.createElement("legend");
   name.textContent=side+": "+aspect; set.append(name);
   for(let v=1;v<=5;v++){const b=document.createElement("button"),f=side+" "+aspect; b.textContent=v; b.setAttribute("aria-pressed",mine()[f]===v);
    b.onclick=()=>{mine()[f]=v;keep();show()}; set.append(b," ")} box.append(set)} return box}));
 $("state").textContent=`${at+1} of ${items.length}, ${items.filter(full).length} complete`;
 $("back").disabled=at===0; $("next").disabled=at===items.length-1}
$("back").onclick=()=>{at--;show()}; $("next").onclick=()=>{at++;show()};
$("note").oninput=e=>{mine().note=e.target.value;keep()};
$("who").value=kept.who||""; $("who").oninput=e=>{kept.who=e.target.value;keep()};
$("save").onclick=()=>{const q=s=>`"${String(s).replaceAll('"','""')}"`;
 const lines=[["item",...fields,"comment"].join(","),...items.map(i=>[i.item,...fields.map(f=>kept[i.item]?.[f]||""),kept[i.item]?.note||""].map(q).join(","))];
 const a=document.createElement("a"); a.href=URL.createObjectURL(new Blob(["\\ufeff"+lines.join("\\n")],{type:"text/csv"}));
 a.download=`ratings-__TARGET__-${(kept.who||"rater").replace(/[^\\w-]/g,"_")}.csv`; a.click()};
show();
</script></html>
"""


def form(items: list[dict], target: str, seed: int) -> str:
    name, direction = DIALECTS[target]
    # Text must not be able to close the script element.
    embedded = json.dumps(items, ensure_ascii=False).replace("<", "\\u003c")
    page = PAGE.replace("__NAME__", name).replace("__TARGET__", target)
    page = page.replace("__DIR__", direction).replace("__SEED__", str(seed))
    return page.replace("__ITEMS__", embedded)


def read_ratings(path: Path, known: set[str]) -> dict[str, dict[str, int]]:
    """Complete rows only: a sentence counts if all four ratings are there."""
    fields = [f"{side} {aspect}" for side in "AB" for aspect in ASPECTS]
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            values = [row[f].strip() for f in fields]
            if row["item"] not in known or any(v not in ("", *"12345") for v in values):
                raise ValueError(
                    f"{path.name}: item {row['item']!r} is unknown or invalid"
                )
            if all(values):
                result[row["item"]] = dict(zip(fields, map(int, values), strict=True))
    return result


def score(
    ratings: list[dict], key: dict, *, seed: int = 1729, samples: int = 5000
) -> dict:
    """Means over raters, and the paired gap to the human translation."""
    shared = sorted(set.intersection(*(set(r) for r in ratings)))
    if not shared:
        raise ValueError("No sentence was rated completely by everybody")
    random = np.random.default_rng(seed)
    result: dict = {"raters": len(ratings), "sentences": len(shared)}
    for aspect in ASPECTS:
        values = {
            who: np.array(
                [
                    np.mean([r[i][f"{'A' if key[i]['A'] == who else 'B'} {aspect}"] for r in ratings])
                    for i in shared
                ]
            )
            for who in ("system", "reference")
        }  # fmt: skip
        gaps = values["system"] - values["reference"]
        picks = random.integers(0, len(gaps), (samples, len(gaps)))
        result[aspect] = {
            "system": round(float(values["system"].mean()), 2),
            "reference": round(float(values["reference"].mean()), 2),
            "system_rated_4_or_better": round(float((values["system"] >= 4).mean()), 3),
            "difference": round(float(gaps.mean()), 2),
            "interval_95": [
                round(float(v), 2)
                for v in np.percentile(gaps[picks].mean(axis=1), [2.5, 97.5])
            ],
        }
        if len(ratings) == 2:
            pairs = [
                abs(ratings[0][i][f"{s} {aspect}"] - ratings[1][i][f"{s} {aspect}"])
                for i in shared
                for s in "AB"
            ]
            result[aspect]["raters_differ_by_at_most_1"] = round(float(np.mean([p <= 1 for p in pairs])), 3)  # fmt: skip
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("sample")
    scoring = commands.add_parser("score")
    scoring.add_argument("target", choices=DIALECTS)
    scoring.add_argument("ratings", nargs="+", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    folder, seed = args.root / OUTPUT, config(args.root)["seed"]
    if args.command == "score":
        key = json.loads((folder / "key.json").read_text("utf-8"))[args.target]
        found = score([read_ratings(p, set(key)) for p in args.ratings], key, seed=seed)
        print(json.dumps(found, indent=2))
        return
    if (folder / "key.json").exists():
        raise SystemExit("The sample exists already. Ratings may depend on it.")
    records = data.rows(args.root, data.PARALLEL, "test")
    lines = (
        (args.root / RUNS / "translation-test.jsonl").read_text("utf-8").splitlines()
    )
    found, keys = [json.loads(line) for line in lines], {}
    folder.mkdir(parents=True, exist_ok=True)
    for target in DIALECTS:
        items, keys[target] = draw(records, found, target, seed)
        (folder / f"rating-{target}.html").write_text(
            form(items, target, seed), "utf-8"
        )
    (folder / "key.json").write_bytes(encoded(keys))
    print(f"Forms for {', '.join(DIALECTS)} in {folder}")


if __name__ == "__main__":
    main()
