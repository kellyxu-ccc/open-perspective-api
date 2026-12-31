# Data

We do not release any texts. Many of the sources do not allow redistribution, and the data contains toxic, hateful and
sexually explicit texts by design.

## Datasets

[`datasets.csv`](datasets.csv) lists the 155 datasets with 39.8M scored texts behind the main model: 147 datasets for
training, validation and test, and 8 that are held out completely.

| Column | Meaning |
|---|---|
| `dataset` | name; `a · b` is part `b` of dataset `a` |
| `domain` | one of 8 domains, or `Other` if the texts have no reliable domain |
| `languages` | languages with at least 1% of the texts, most frequent first |
| `instances` | scored texts after removing duplicates and limiting large sources |
| `perturbed` | how many of them are perturbed copies that we generated: typos, misspelled or obfuscated words, back-translations and style rewrites |
| `held_out` | `yes`: never used for training, validation or the main test set |
| `in_nc`, `in_comm` | `yes`: its texts are also in the data of the NC or COMM variant, whose sources allow non-commercial or commercial use; `part`: some of them |
| `reference`, `url` | source |

Every dataset keeps its own licence and terms of use; check them before you use a dataset.

## Scores

The scores of the Perspective API and of our models are on Hugging Face, one row per text:
[open-perspective-api-scores](https://huggingface.co/datasets/open-perspective/open-perspective-api-scores).
