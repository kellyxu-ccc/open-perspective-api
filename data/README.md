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
| `reference`, `url` | source |

Every dataset keeps its own licence and terms of use; check them before you use a dataset.

## Perspective API scores of the test set

[`test_scores.parquet`](test_scores.parquet) has the Perspective API's scores, collected from October 2026, for 363,463
of the 381,353 test texts. It has no texts: `uid` names the dataset and the text's id or position in it. The 17,890 test
texts of `ingex_bsky` are left out, because their ids contain account identifiers.

| Column | Meaning |
|---|---|
| `uid` | identifier of the text; perturbed copies have the id of the original and the kind of perturbation (`id\|kind`) |
| `dataset`, `domain` | as in `datasets.csv`; perturbed copies have those of the original |
| `lang` | language |
| `perturbed` | whether the text is a perturbed copy |
| 20 attribute columns | the API's score, rounded to 4 decimals; empty if we have none, mostly because the API does not support the attribute in that language |

The identifiers, domains and scores are released under CC BY 4.0.
