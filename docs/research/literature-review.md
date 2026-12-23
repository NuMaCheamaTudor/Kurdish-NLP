# Literature review

Each entry was opened at its source (ACL Anthology, arXiv, PubMed Central or DataCite)
on 2026-12-23. Scores quoted from papers were measured on those papers' own data and
splits. They are context, not baselines, unless stated otherwise.

## Multilingual encoders and cross-lingual transfer

- **XLM-R** (Conneau et al. 2020) is pretrained on 100 languages of filtered
  CommonCrawl text and improves most over earlier models on low-resource languages.
  It is the encoder used throughout this project.
- **Pires et al. (2019)** show that multilingual BERT transfers zero-shot even between
  scripts, and best between typologically similar languages. **Wu and Dredze (2019)**
  reach similar conclusions over 5 tasks and 39 languages. Together they motivate RQ2
  (Sorani to Kurmanji) and RQ4 (does script matter?).
- **UDify** (Kondratyuk and Straka 2019) trains one encoder with simple per-task softmax
  heads on 124 UD treebanks. Low-resource languages benefit most from the extra
  annotation. Our joint model uses the same plain design: shared encoder, linear heads.
- **Glavaš and Vulić (2021)** study whether intermediate syntactic training helps
  downstream tasks. It is the closest precedent for asking whether POS supervision helps
  another task through a shared encoder.
- **Kendall et al. (2017)** weigh task losses by learned uncertainty. The
  code supports this as an ablation; equal weighting is the default.

## Kurdish named entity recognition

| Work | Dialect | Data | Labels | Reported result |
| --- | --- | --- | --- | --- |
| Adyan (Chovyan and Nabi 2025) | Sorani | news, 15 types | **Automatic**: 12,030-entry lexicon; manual validation of a random 30% | dataset paper |
| AgaCKNER (Abdalla et al. 2025) | Sorani | 2,534 sentences of Rudaw news, 5 types | Manual, two linguists, kappa 0.92 | CRF F1 0.825; BiLSTM 0.706 |
| KuNER (Nawzad and Hassani 2025) | Kurmanji | 7,919 sentences of news | Manual, native speakers | XLM-R F1 0.8735 on PER, LOC, ORG |
| Abdullah et al. (2024) | Kurdish | own corpus | - | RoBERTa fine-tuning |

Two consequences for this thesis:

1. The project's Sorani NER models were trained and tested on Adyan. Their F1 measures
   agreement with largely automatic labels. AgaCKNER is therefore used as an external,
   human-labelled check (RQ5).
2. The KuNER paper evaluates three types, while the released files also contain MISC.
   Our four-type scores are not directly comparable with 0.8735.

AgaCKNER and Adyan each describe themselves as the first Sorani NER dataset. We make no
priority claim about either.

## Kurdish part-of-speech tagging

- **UD Kurmanji** (Gökırmak and Tyers 2017) is the reference treebank: 754 sentences,
  of which only 20 are the official training file.
- **Morad et al. (2024)** add a manually annotated set of 136 sentences (2,937 tokens).
  Their best model, fine-tuned XLM-R, reaches accuracy 0.87 and macro F1 0.77. They train on
  UD Kurmanji *including the official test file* and use their own set for testing, with a
  slightly different tagset. Their score cannot be compared with a UD test score.
- **Sabr et al. (2025)** propose a detailed Central Kurdish tagset.
- **Kurdish_POS** (Taher Karim 2026, 10.57967/hf/9940) is the Sorani POS data used here.
- **KLPT** (Ahmadi 2020) is the main general Kurdish toolkit: preprocessing, stemming,
  tokenization, lemmatization and transliteration.

## Text classification for dialect identification

**fastText** (Joulin et al. 2017) is often on par with neural classifiers at a fraction
of the cost. It is one of the project's two frozen language-ID systems.

## Gap addressed

We found no published system that trains Sorani and Kurmanji NER, POS and dialect
identification in one model and compares it with single-task models under a fixed
protocol. This statement is limited to the sources above and a non-exhaustive search. It
is not a claim to be first.

## References

- Abdalla, B., Nabi, R. M., Eshkiki, H., Caraffini, F. (2025). *Named Entity Recognition
  for the Kurdish Sorani Language: Dataset Creation and Comparative Analysis.*
  arXiv:2511.22315. Data: 10.17632/b3wvj6jgx8.2.
- Abdullah, A. A., et al. (2024). *NER-RoBERTa: Fine-Tuning RoBERTa for Named Entity
  Recognition (NER) within low-resource languages.* arXiv:2412.15252.
- Ahmadi, S. (2020). *KLPT - Kurdish Language Processing Toolkit.* NLP-OSS.
  aclanthology.org/2020.nlposs-1.11
- Chovyan, W., Nabi, R. (2025). *Adyan: automated annotating named entity recognition
  dataset for Sorani Kurdish language.* PMC12433466. Data: 10.17632/6gffcrcj75.2.
- Conneau, A., et al. (2020). *Unsupervised Cross-lingual Representation Learning at
  Scale.* ACL. aclanthology.org/2020.acl-main.747
- Glavaš, G., Vulić, I. (2021). *Is Supervised Syntactic Parsing Beneficial for Language
  Understanding Tasks? An Empirical Investigation.* EACL. aclanthology.org/2021.eacl-main.270
- Gökırmak, M., Tyers, F. M. (2017). *A Dependency Treebank for Kurmanji Kurdish.*
  Depling. aclanthology.org/W17-6509
- Joulin, A., et al. (2017). *Bag of Tricks for Efficient Text Classification.* EACL.
  aclanthology.org/E17-2068
- Kendall, A., Gal, Y., Cipolla, R. (2017). *Multi-Task Learning Using Uncertainty to
  Weigh Losses for Scene Geometry and Semantics.* arXiv:1705.07115.
- Kondratyuk, D., Straka, M. (2019). *75 Languages, 1 Model: Parsing Universal
  Dependencies Universally.* EMNLP-IJCNLP. aclanthology.org/D19-1279
- Morad, P., Ahmadi, S., Gatti, L. (2024). *Part-of-Speech Tagging for Northern Kurdish.*
  MWE-UD. aclanthology.org/2024.mwe-1.11
- Nawzad, A., Hassani, H. (2025). *Fine-tuning XLM-RoBERTa for Named Entity Recognition
  in Kurmanji Kurdish.* WiNLP, 41-45. aclanthology.org/2025.winlp-main.8
- Nivre, J., et al. (2020). *Universal Dependencies v2: An Evergrowing Multilingual
  Treebank Collection.* LREC, 4034-4043. aclanthology.org/2020.lrec-1.497
- Pires, T., Schlinger, E., Garrette, D. (2019). *How Multilingual is Multilingual BERT?*
  ACL. aclanthology.org/P19-1493
- Sabr, S. S., et al. (2025). *A Comprehensive Part-of-Speech Tagging to Standardize
  Central-Kurdish Language.* arXiv:2504.19645.
- Taher Karim, S. H. (2026). *Kurdish_POS.* 10.57967/hf/9940.
- Wu, S., Dredze, M. (2019). *Beto, Bentz, Becas: The Surprising Cross-Lingual
  Effectiveness of BERT.* EMNLP-IJCNLP. aclanthology.org/D19-1077
