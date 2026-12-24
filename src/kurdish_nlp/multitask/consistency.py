"""How consistently does each NER corpus label the same word?

    python -m kurdish_nlp.multitask.consistency

Training and development labels only, apart from AgaCKNER, which has no other
part; its labels are counted here, no model is run. Some inconsistency is real
ambiguity, so the numbers are only meaningful next to each other.

``conflicts`` looks for the opposite problem: words that Adyan labels the same way
almost every time while linguists almost never do.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from kurdish_nlp.corpora.releases import encoded, load

from .classical import key
from .tasks import records

OUTPUT = Path("docs/research/results/label-consistency.json")
SHARED_TYPES = ("PER", "LOC", "ORG")  # Types that both label sets contain.
MINIMUM = 5  # A rarer word says little about consistency.


def consistency(rows: list[dict]) -> dict:
    """Entity-or-not agreement of every token with its word's usual status."""
    words: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        for token, label in zip(row["tokens"], row["labels"], strict=True):
            words[key(token)][label != "O"] += 1
    kept = {w: c for w, c in words.items() if sum(c.values()) >= MINIMUM}
    tokens = sum(sum(c.values()) for c in kept.values())
    against = sum(min(c[True], c[False]) for c in kept.values())
    entity = sum(c[True] for c in kept.values())
    mixed = [c for c in kept.values() if c[True] and c[False]]
    # Entity tokens of words that are ordinary words most of the time.
    minority = sum(c[True] for c in mixed if c[True] < c[False])
    return {
        "records": len(rows),
        "frequent_words": len(kept),
        "tokens_of_frequent_words": tokens,
        "entity_tokens": entity,
        "tokens_against_usual_status": against / tokens,
        "entity_tokens_on_usually_plain_words": minority / entity,
        "entity_words_with_mixed_status": len(mixed)
        / sum(1 for c in kept.values() if c[True]),
    }


def conflicts(silver: list[dict], human: list[dict], shown: int = 15) -> dict:
    """Silver entity tokens on words that people usually leave unlabelled.

    Only words that are frequent in both corpora can be judged. For those, a word
    counts as a conflict if most silver tokens are entities and most human tokens
    are not. The same comparison the other way round shows what is missed.
    """

    def table(rows):
        words: dict[str, Counter] = defaultdict(Counter)
        for row in rows:
            for token, label in zip(row["tokens"], row["labels"], strict=True):
                words[key(token)][label.partition("-")[2] or "O"] += 1
        return {w: c for w, c in words.items() if sum(c.values()) >= MINIMUM}

    ours, theirs = table(silver), table(human)
    shared = ours.keys() & theirs.keys()

    def plain(counter):
        return 2 * counter["O"] > sum(counter.values())

    judged, wrong, words = Counter(), Counter(), []
    persons = Counter()  # PER has the same meaning in both label sets.
    missed, labelled = Counter(), Counter()
    for word in shared:
        mine, people = ours[word], theirs[word]
        for kind, count in mine.items():
            if kind != "O":
                judged[kind] += count
        if not plain(people):
            usual = max((k for k in people if k != "O"), key=lambda k: people[k])
            if usual != "PER" and mine["PER"]:
                persons[word] = mine["PER"]
        entity = sum(mine.values()) - mine["O"]
        if plain(people) and not plain(mine):
            for kind, count in mine.items():
                if kind != "O":
                    wrong[kind] += count
            words.append((entity, word))
        if not plain(people):
            for kind in SHARED_TYPES:
                labelled[kind] += people[kind]
                missed[kind] += people[kind] if plain(mine) else 0
    words.sort(key=lambda item: (-item[0], item[1]))
    everything = Counter(
        label.partition("-")[2]
        for row in silver
        for label in row["labels"]
        if label != "O"
    )
    return {
        "shared_frequent_words": len(shared),
        # Names are often rare, so judged words over-represent ordinary words.
        # Shares of all tokens are the cautious figures.
        "person_tokens": {
            "all": everything["PER"],
            "judged": judged["PER"],
            "on_words_people_leave_unlabelled": wrong["PER"],
            "on_words_people_give_another_type": persons.total(),
        },
        "silver_entity_tokens_judged": judged.total(),
        "on_words_people_leave_unlabelled": wrong.total() / judged.total(),
        "by_type": {
            k: {"judged": judged[k], "share": wrong[k] / judged[k]}
            for k, _ in judged.most_common()
        },
        "person_tokens_on_words_people_give_another_type": {
            "share": persons.total() / judged["PER"] if judged["PER"] else 0.0,
            "most_frequent": dict(persons.most_common(5)),
        },
        "human_entity_tokens_on_words_silver_leaves_unlabelled": {
            k: {"judged": n, "share": missed[k] / n} for k, n in labelled.items() if n
        },
        "most_frequent": [
            {
                "word": w,
                "silver": dict(ours[w].most_common(3)),
                "human": dict(theirs[w].most_common(3)),
            }
            for _, w in words[:shown]
        ],
    }


def analyse(root: Path) -> dict:
    adyan = [r for s in ("train", "dev") for r in records(root, "ckb-ner", s)]
    kuner = [r for s in ("train", "dev") for r in records(root, "kmr-ner", s)]
    aga = load(root, "sorani-ner-external-v1.0", "test")
    # Consistency depends on corpus size, so Adyan is also cut to the others' sizes.
    return {
        "minimum_occurrences": MINIMUM,
        "corpora": {
            "adyan": consistency(adyan),
            "adyan, same size as kuner": consistency(
                adyan[:: len(adyan) // len(kuner)][: len(kuner)]
            ),
            "kuner": consistency(kuner),
            "adyan, same size as agackner": consistency(
                adyan[:: len(adyan) // len(aga)][: len(aga)]
            ),
            "agackner": consistency(aga),
        },
        "adyan_against_agackner": conflicts(adyan, aga),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    result = analyse(args.root)
    (args.root / OUTPUT).write_bytes(encoded(result))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
