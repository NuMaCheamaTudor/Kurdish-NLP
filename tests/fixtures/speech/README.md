# Audio fixture

`live-en-ro.wav`, 16 kHz mono, two read sentences with pauses of quiet artificial noise:

1. English: "The first cases of the disease this season were reported in late July."
2. Romanian: "Când apelezi pe cineva aflat la mii de kilometri distanță, faci asta printr-un satelit."

The recordings are from the development part of [FLEURS](https://huggingface.co/datasets/google/fleurs)
(Conneau et al., 2022, Google), license [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), files
`en_us/5498038997689553356.wav` and `ro_ro/2574208075569565007.wav`. We joined them and added the pauses.
Tests use it to check that the system works, not how well.
