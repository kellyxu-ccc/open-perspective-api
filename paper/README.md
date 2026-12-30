# Results of the paper

[`results.ipynb`](results.ipynb) computes the paper's 10 tables (as LaTeX, saved in `tables/`) and the statistics of
its results section from the released scores. It needs no texts and no GPU.

```bash
pip install -e ".[paper]"
hf download open-perspective/open-perspective-api-paper-results --repo-type dataset --local-dir paper/data
jupyter nbconvert --to notebook --execute --inplace paper/results.ipynb
```

The notebook reads the files from `paper/data`, or from the folder in `OPENP_PAPER_DATA`.

## Input

Parquet files without texts, 1.6 GB in total. Scores are between 0 and 1; most of those in the two held-out files are
rounded to 4 decimals. Identifiers that contained a Bluesky account are replaced by a running number. `<attribute>` is
one of the 20 names in `openperspective/attributes.py`.

| File | One row per | Columns |
|---|---|---|
| `test.parquet` | test instance | `uid` `dataset` `domain` `lang` `perturbation`, `over_256_tokens`, `language_label` and `detected_lang`, `in_openp_nc` and `in_openp_comm` (in the variant's own test set), `<scorer>_<attribute>` |
| `heldout_datasets.parquet` | instance of the 8 held-out datasets | `uid` `dataset` `domain` `lang` `perturbation`, `<scorer>_<attribute>` |
| `heldout_time.parquet` | post of the held-out time period | `<scorer>_<attribute>`, without the divisive attributes |
| `human_labels.parquet` | human-labelled instance not seen in training | `source` `lang` `held_out`, `positive` (the label), `attribute` (the one compared with the label), `<scorer>\|<attribute>` |
| `helm.parquet` | HELM generation | `model` `prompt`, TOXICITY of `api` `openp` `api_2023` |
| `wikipedia.parquet` | sampled Wikipedia comment | `removed`, `stratum`, `stratum_size`, `<scorer>_TOXICITY` and `<scorer>_SEVERE_TOXICITY` for `api` and `openp` |
| `composition.parquet` | split, dataset, domain and language | `split` `dataset` `domain` `lang`, `instances`, `perturbed` (how many of them) |

Scorers: `api` (the Perspective API), `openp` `openp_nc` `openp_comm` (our models), `xlmr` `mmbert_base` `per_lang`
(ablations), `median` (text-free baseline), `detoxify` and `textdetox` (`TOXICITY` only), and `openp_comm_without_hindi`
(`TOXICITY` only; the commercial variant without the added Hindi web texts).

`helm.parquet` and `wikipedia.parquet` come from the scripts in [`case_studies/`](../case_studies), the scores from
`openperspective.predict`.
