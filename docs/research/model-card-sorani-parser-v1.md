# Model card: Sorani parser v1 (experimental)

| | |
| --- | --- |
| Task | Universal parts of speech (17), word features (685 combinations) and dependency trees (41 relations) for Sorani in Arabic script |
| Architecture | XLM-RoBERTa base encoder, two linear layers, a biaffine scorer for arcs and one for relations, maximum spanning tree with one root |
| Run | `parser`, seed 1729. Fixed before the held-out evaluation |
| Training data | [Darbest v3](datasets.md#sorani-ud-darbest-v10), 54,400 sentences. **An LLM wrote the labels**; experts corrected a part |
| Size | 1.1 GB |
| Integrity | Digest pinned in `configs/parsing/deployment-v1.lock.json`; the server checks it before loading |
| Availability | Local export; not hosted publicly |
| State | **Experimental.** An option for Sorani grammar in the Studio, not the default |
| Licence of the training data | **CC BY-NC 4.0: non-commercial use only** |

## Results

Scores of exactly these weights on 500 sentences verified by people, with given words. Means of three seeds and the discussion are in the [results](parsing-results.md).

| Metric | Score | Most frequent analysis |
| --- | ---: | ---: |
| UPOS | 96.13 | 94.45 |
| UFeats, all features of a word | 90.29 | 87.57 |
| UAS | 84.73 | 25.26 |
| LAS, without subtypes | 81.28 | 19.20 |

## When to use it

- To see the structure of a Sorani sentence, or as a first draft for annotators.
- For parts of speech with the 17 universal tags. The Studio's default Sorani tagger has eight coarse tags that experts corrected.

## Limitations

- About one word in five has a wrong head or relation, and two trees in three contain at least one wrong head.
- Objects, adverbs and adverbial clauses are the weakest frequent relations.
- It was tested on news and books in standard Sorani only, not on conversation, social media, poetry or other dialects.
- It gives no lemmas, although the treebank has them.
- It always returns a complete tree, also for text that is not a sentence or not Sorani.
- Probabilities are not calibrated.

Use it for research, teaching and annotation with human review, not for decisions about people.
