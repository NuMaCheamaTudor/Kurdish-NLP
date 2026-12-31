# Literature review

Each entry was opened at its source (ACL Anthology, arXiv, PubMed Central or DataCite)
on 2026-12-23, those on distillation and label noise on 2026-12-25. Scores quoted from papers were measured on those papers' own data and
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

## Kurdish syntax and morphology

- **Darbest** (Abdullah and Nabi 2026) is the first large Sorani treebank that we know of: 69,000 sentences, labelled by an LLM and partly corrected. Its description gives no parsing scores, and a search on
  2026-12-26 found none for Sorani elsewhere. Our parser therefore has only simple baselines to be compared with.
- **UD Kurmanji** took part in the CoNLL shared tasks as a low-resource language.
- **Dozat and Manning (2017)** score every pair of words with a biaffine function and train heads and relations as two classification tasks. We use their scorer and layer sizes on top of XLM-R.
- **Zeman et al. (2018)** define the scores of the CoNLL 2018 shared task, which we follow. Their LAS ignores relation subtypes such as the *poss* in *nmod:poss*.

## Text classification for dialect identification

**fastText** (Joulin et al. 2017) is often on par with neural classifiers at a fraction
of the cost. It is one of the project's two frozen language-ID systems.

## Knowledge distillation

- **Hinton et al. (2015)** train a small model on the softened output probabilities of a large model
  or an ensemble. Our teacher loss, with a temperature and the T² factor, is theirs.
- **Clark et al. (2019)** are the closest precedent. Single-task teachers train one multi-task BERT model, and the
  weight moves gradually from the teacher to the labels (*teacher annealing*). They report steady gains over
  ordinary multi-task training on GLUE. We keep a constant weight, so that the teachers' influence is the same
  in all arms. Annealing remains untested here.
- **Wu et al. (2020)** use NER models of other languages as teachers for unlabelled text in the target
  language. Our Kurmanji referee for Sorani follows the same idea, but only where a given label is doubted.
- **Stanton et al. (2021)** find that students often differ much from their teachers even when they could match
  them, and that a closer match does not always generalize better. We therefore measure
  how often students repeat teacher errors and do not assume it.
- **Kim et al. (2021)** show that the KL loss approaches label matching at low temperatures and logit
  matching at high ones, which motivates our two temperature ablations.

## Wrong labels

- **Guo et al. (2017)** show that modern networks are poorly calibrated and that one temperature often
  repairs it. We use this for the confidence weights. It corrects confidence only with respect to
  the labels used for fitting: on Adyan, a calibrated teacher is still confident in Adyan's errors.
- **Zhang and Sabuncu (2018)** propose generalized cross-entropy, which limits the influence of labels that the
  model finds unlikely. It is our robust baseline.
- **Wang et al. (2019)** (CrossWeigh) find label mistakes in 5.38% of the CoNLL-2003 test sentences. They train
  on folds and give suspicious sentences less weight. **Northcutt et al. (2021)** estimate label errors
  from out-of-sample predictions, assuming noise that depends only on the class.
- **Liang et al. (2020)** (BOND) and **Meng et al. (2021)** (RoSTER) train NER from knowledge-base matches,
  with self-training and noise-robust losses.

The methods in the last two points learn what is normal from the noisy labels themselves. Adyan's errors come from a word
list, so the same word is wrong nearly every time, and folds or self-training may confirm them. Our first
attempt failed in exactly this way (see the [distillation protocol](distillation-protocol.md)). The rule we use relies
on teachers that never saw these labels.

## Gap addressed

We found no published system that trains Sorani and Kurmanji NER, POS and dialect
identification in one model and compares it with single-task models under a fixed
protocol. This statement is limited to the sources above and a non-exhaustive search. It
is not a claim to be first.

## Learning from unlabelled text and from ensembles

- **Self-training.** A model labels new text and a student learns from it. **Xie et al. (2019)** do this with a teacher that labels without noise and a student
  trained with noise such as dropout. Our text arms follow that pattern, with one round and a student of equal size.
- **Oliver et al. (2018)** show that semi-supervised methods look better than they are when the baseline gets less tuning, and that unlabelled data from other classes can hurt.
  We therefore keep all settings equal and compare filtered with unfiltered labels.
- **Lakshminarayanan et al. (2016)** average the probabilities of networks that differ only in their random start. The average is better calibrated than one network. Our
  teachers are such ensembles of three.

## Speech recognition and translation

- **Radford et al. (2022)** train Whisper on 680,000 hours of web audio with weak labels. It recognizes about 100 languages, Romanian among them and Kurdish not. It always reads 30 seconds at once and was not made for streams.
- **Macháček et al. (2023)** turn it into a streaming system: the model transcribes a growing piece of audio again and again, and text counts as stable when two transcriptions in a row agree. We use this rule for unfinished text.
- **Koenecke et al. (2024)** find that Whisper sometimes writes whole phrases that nobody said, more often when the audio contains long pauses. We therefore remove pauses with a separate voice detector and discard text that is uncertain or repeats itself.
- **NLLB Team (2022)** publish one translation model for about 200 languages, with Sorani and Kurmanji among them, and FLORES-200 for its evaluation. **Conneau et al. (2022)** let people read FLORES sentences aloud (FLEURS), so the same sentence exists as speech and as
  human translation.
- **Popović (2017)** proposes chrF++, which compares characters and words. It suits languages with many word forms better than BLEU, but it still measures only the overlap with a reference.

## References

- Abdalla, B., Nabi, R. M., Eshkiki, H., Caraffini, F. (2025). *Named Entity Recognition
  for the Kurdish Sorani Language: Dataset Creation and Comparative Analysis.*
  arXiv:2511.22315. Data: 10.17632/b3wvj6jgx8.2.
- Abdullah, A. A., et al. (2024). *NER-RoBERTa: Fine-Tuning RoBERTa for Named Entity
  Recognition (NER) within low-resource languages.* arXiv:2412.15252.
- Abdullah, G., Nabi, R. (2026). *Darbest Dataset: A Large-Scale Universal Dependencies Treebank for
  Central Kurdish (Standard Sorani).* Mendeley Data. 10.17632/msy32gzj9j.3.
- Ahmadi, S. (2020). *KLPT - Kurdish Language Processing Toolkit.* NLP-OSS.
  aclanthology.org/2020.nlposs-1.11
- Al-Raghefy, H., Maghdid, H. S., Taher, A. H. (2026). *CKL Corpus: A Manually Annotated Central
  Kurdish Corpus for Part-of-Speech Tagging.* Zenodo. 10.5281/zenodo.21320625.
- Chovyan, W., Nabi, R. (2025). *Adyan: automated annotating named entity recognition
  dataset for Sorani Kurdish language.* PMC12433466. Data: 10.17632/6gffcrcj75.2.
- Clark, K., Luong, M.-T., Khandelwal, U., Manning, C. D., Le, Q. V. (2019). *BAM! Born-Again
  Multi-Task Networks for Natural Language Understanding.* arXiv:1907.04829.
- Conneau, A., et al. (2020). *Unsupervised Cross-lingual Representation Learning at
  Scale.* ACL. aclanthology.org/2020.acl-main.747
- Conneau, A., et al. (2022). *FLEURS: Few-shot Learning Evaluation of Universal Representations of
  Speech.* arXiv:2205.12446.
- Dozat, T., Manning, C. D. (2017). *Deep Biaffine Attention for Neural Dependency Parsing.* ICLR.
  arXiv:1611.01734.
- Glavaš, G., Vulić, I. (2021). *Is Supervised Syntactic Parsing Beneficial for Language
  Understanding Tasks? An Empirical Investigation.* EACL. aclanthology.org/2021.eacl-main.270
- Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). *On Calibration of Modern Neural
  Networks.* arXiv:1706.04599.
- Gökırmak, M., Tyers, F. M. (2017). *A Dependency Treebank for Kurmanji Kurdish.*
  Depling. aclanthology.org/W17-6509
- Haig, G., Vollmer, M., Thiele, H. (2023). *Multi-CAST Northern Kurdish.* In Haig, G., Schnell, S.
  (eds.), Multi-CAST, version 2311. University of Bamberg. multicast.aspra.uni-bamberg.de/#nkurd
- Hinton, G., Vinyals, O., Dean, J. (2015). *Distilling the Knowledge in a Neural Network.*
  arXiv:1503.02531.
- Joulin, A., et al. (2017). *Bag of Tricks for Efficient Text Classification.* EACL.
  aclanthology.org/E17-2068
- Karim, S. (2026). *A BIO-Annotated Named Entity Recognition Dataset for Sorani (Central)
  Kurdish (V1).* Mendeley Data. 10.17632/8xvxmpwrv6.1.
- Kendall, A., Gal, Y., Cipolla, R. (2017). *Multi-Task Learning Using Uncertainty to
  Weigh Losses for Scene Geometry and Semantics.* arXiv:1705.07115.
- Kim, T., Oh, J., Kim, N., Cho, S., Yun, S.-Y. (2021). *Comparing Kullback-Leibler Divergence and
  Mean Squared Error Loss in Knowledge Distillation.* arXiv:2105.08919.
- Koenecke, A., Choi, A. S. G., Mei, K. X., Schellmann, H., Sloane, M. (2024). *Careless Whisper:
  Speech-to-Text Hallucination Harms.* arXiv:2402.08021.
- Kondratyuk, D., Straka, M. (2019). *75 Languages, 1 Model: Parsing Universal
  Dependencies Universally.* EMNLP-IJCNLP. aclanthology.org/D19-1279
- Lakshminarayanan, B., Pritzel, A., Blundell, C. (2016). *Simple and Scalable Predictive Uncertainty
  Estimation using Deep Ensembles.* arXiv:1612.01474.
- Liang, C., et al. (2020). *BOND: BERT-Assisted Open-Domain Named Entity Recognition with Distant
  Supervision.* arXiv:2006.15509.
- Macháček, D., Dabre, R., Bojar, O. (2023). *Turning Whisper into Real-Time Transcription System.*
  arXiv:2307.14743.
- Meng, Y., et al. (2021). *Distantly-Supervised Named Entity Recognition with Noise-Robust
  Learning and Language Model Augmented Self-Training.* arXiv:2109.05003.
- Morad, P., Ahmadi, S., Gatti, L. (2024). *Part-of-Speech Tagging for Northern Kurdish.*
  MWE-UD. aclanthology.org/2024.mwe-1.11
- Nawzad, A., Hassani, H. (2025). *Fine-tuning XLM-RoBERTa for Named Entity Recognition
  in Kurmanji Kurdish.* WiNLP, 41-45. aclanthology.org/2025.winlp-main.8
- Nivre, J., et al. (2020). *Universal Dependencies v2: An Evergrowing Multilingual
  Treebank Collection.* LREC, 4034-4043. aclanthology.org/2020.lrec-1.497
- NLLB Team (2022). *No Language Left Behind: Scaling Human-Centered Machine Translation.*
  arXiv:2207.04672.
- Northcutt, C. G., Jiang, L., Chuang, I. L. (2021). *Confident Learning: Estimating Uncertainty in
  Dataset Labels.* arXiv:1911.00068.
- Oliver, A., Odena, A., Raffel, C., Cubuk, E. D., Goodfellow, I. J. (2018). *Realistic Evaluation of
  Deep Semi-Supervised Learning Algorithms.* arXiv:1804.09170.
- Pires, T., Schlinger, E., Garrette, D. (2019). *How Multilingual is Multilingual BERT?*
  ACL. aclanthology.org/P19-1493
- Popović, M. (2017). *chrF++: words helping character n-grams.* WMT, 612-618. aclanthology.org/W17-4770
- Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., Sutskever, I. (2022). *Robust Speech
  Recognition via Large-Scale Weak Supervision.* arXiv:2212.04356.
- Rawf, K. M., Abdullah, A., Hussein, A., Mohammed, H. (2025). *KurCorpus 2B: A Multidialectal
  2-Billion-Token Corpus for Kurdish Language Modeling.* Mendeley Data. 10.17632/fb5xhhn6m5.1.
- Sabr, S. S., et al. (2025). *A Comprehensive Part-of-Speech Tagging to Standardize
  Central-Kurdish Language.* arXiv:2504.19645.
- Stanton, S., Izmailov, P., Kirichenko, P., Alemi, A. A., Wilson, A. G. (2021). *Does Knowledge
  Distillation Really Work?* arXiv:2106.05945.
- Taher Karim, S. H. (2026). *Kurdish_POS.* 10.57967/hf/9940.
- Wang, Z., et al. (2019). *CrossWeigh: Training Named Entity Tagger from Imperfect Annotations.*
  arXiv:1909.01441.
- Wu, Q., Lin, Z., Karlsson, B. F., Lou, J.-G., Huang, B. (2020). *Single-/Multi-Source Cross-Lingual
  NER via Teacher-Student Learning on Unlabeled Data in Target Language.* arXiv:2004.12440.
- Wu, S., Dredze, M. (2019). *Beto, Bentz, Becas: The Surprising Cross-Lingual
  Effectiveness of BERT.* EMNLP-IJCNLP. aclanthology.org/D19-1077
- Xie, Q., Luong, M.-T., Hovy, E., Le, Q. V. (2019). *Self-training with Noisy Student improves
  ImageNet classification.* arXiv:1911.04252.
- Zeman, D., et al. (2018). *CoNLL 2018 Shared Task: Multilingual Parsing from Raw Text to Universal
  Dependencies.* aclanthology.org/K18-2001
- Zhang, Z., Sabuncu, M. R. (2018). *Generalized Cross Entropy Loss for Training Deep Neural
  Networks with Noisy Labels.* arXiv:1805.07836.
