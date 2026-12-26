# A Sorani parser: results and discussion

Can a model learn Sorani syntax and morphology from labels that an LLM wrote? This is question C7 of the [data-centric protocol](data-centric-protocol.md). It was registered before any training on
[Darbest](datasets.md#sorani-ud-darbest-v10). The test data are the 500 sentences that people verified. Each locked model was scored on them once. All numbers come from
[`test.json`](results/parsing/test.json); the official script of the CoNLL 2018 shared task [confirms them](results/parsing/audit.json).

## Answer

**Yes for syntax. For parts of speech, most of the score is memory.**

| System | Seeds | UPOS | UFeats | UAS | LAS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parser, 54,400 training sentences | 3 | 96.22 | 90.39 | 84.93 | 81.45 |
| Parser, 9,940 sentences | 1 | 89.98 | 83.91 | 76.39 | 69.13 |
| Parser, 1,988 sentences | 1 | 73.98 | 63.69 | 40.84 | 32.55 |
| Baseline: most frequent analysis, attached to the previous or next word | - | 94.45 | 87.57 | 25.26 | 19.20 |
| *Parser minus baseline* | | +1.76 | +2.83 | +59.67 | +62.24 |

Share of the 8,509 words that are correct, with given words. *UPOS*: part of speech. *UFeats*: all features of the word. *UAS*: its head. *LAS*: its head and relation, without subtypes; with subtypes
it is 80.82. The 95% interval of the parser's LAS is 80.07 to 82.91, that of the difference in UPOS 1.29 to 2.25. The seeds differ by 0.23 LAS points (standard deviation).

## Discussion

- **A word list alone reaches 94.45 UPOS.** 96% of the words in the verified sentences also occur in the training part, and most words nearly always have the same tag. A high tagging score on
  this treebank therefore proves little. On the 332 occurrences of words that are not in the training part, the parser tags 87.05 correctly and the word list 47.29. Our registered expectation, UPOS above 90%, was met, but it was too easy a
  criterion.
- **Syntax is learned.** Attachment cannot be looked up, and the parser is 59.67 points above the baseline. On unseen words its LAS is still 74.30.
- **More silver data helped up to the full size.** From 9,940 to 54,400 sentences LAS rises by 12 points. All runs make one pass, so the smaller runs also had fewer updates. The table does not separate the two causes.
- **Scores on people's labels are not lower than on the LLM's.** LAS on the LLM-labelled development part is 79.06 to 79.69. This fits a model that learned more than the LLM's mistakes, but see the first limitation.

**Where it fails.** One tree in three is completely right (32.93). Heads that are the next or previous word are found in 92.60 of 100 cases, those five to nine words away in 73.07. Among the frequent relations,
prepositions (*case*, 96.41) and determiners (94.44) are easy; objects (64.42), adverbs (63.30) and adverbial clauses (48.68) are hard. A third of the tagging errors confuse nouns and
adjectives, which look alike in Sorani; another fifth confuse names and common nouns.

An example from outside the corpus: in ئەو کوڕەی کە دوێنێ هات برای منە ("the boy who came yesterday is my brother") the parser finds the relative clause, but takes برای ("brother of") for a function word
and attaches it wrongly. Its probability for that part of speech was below one half.

## Limitations

1. **The verified labels may not be independent of the LLM.** If people corrected LLM output instead of labelling from nothing, they may have left errors that look plausible. The authors also chose their LLM on these sentences. Both would favour our
   parser. The description does not say how the verification was done.
2. **We cannot say how good the training labels are.** The official test file contains the verified labels, not what the LLM had written.
3. **One treebank, one style of text.** Training and test sentences come from the same news sites and books. We know of no other Sorani treebank to test on.
4. **Given words.** The scores assume Darbest's own word boundaries. On raw text our splitter reproduces about 99.8% of the words (development part), and its errors come on top.
5. **Non-commercial licence.** Darbest is CC BY-NC 4.0, so the parser is for research and teaching.
6. No published Sorani parsing score was found to compare with.
