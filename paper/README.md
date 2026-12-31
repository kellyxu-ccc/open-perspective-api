# Results of the paper

[`results.ipynb`](results.ipynb) computes the paper's results tables (as LaTeX, saved in `tables/`) and the statistics
quoted in its text. It needs no texts, no PyTorch and no GPU.

```bash
pip install polars pyarrow huggingface_hub jupyter
jupyter nbconvert --to notebook --execute --inplace paper/results.ipynb
```

| File | Content |
|---|---|
| `load.py` | downloads the scores from Hugging Face on first use, at a fixed version |
| `analysis.py` | the calculations: one function per table, which returns a DataFrame of unrounded numbers |
| `latex.py` | the formatting: one function per table with the same name |
| `results.ipynb` | one cell per table; every cell runs without the others |

The input is the dataset [open-perspective-api-scores](https://huggingface.co/datasets/open-perspective/open-perspective-api-scores);
its page describes the files and columns. To read local files instead, for example without a network connection, set
`OPENP_PAPER_DATA` to a folder with the same layout.

`paper/helm.parquet` and `paper/wikipedia.parquet` in that dataset come from the scripts in
[`case_studies/`](../case_studies), the other scores from `openperspective.predict`.
