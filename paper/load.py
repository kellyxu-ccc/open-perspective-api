"""Reads the released scores: https://huggingface.co/datasets/open-perspective/open-perspective-api-scores

Files are downloaded from Hugging Face on first use, always at the same version. To read local files instead, set
OPENP_PAPER_DATA to a folder with the same layout.
"""
import os
from pathlib import Path

import polars as pl
from huggingface_hub import hf_hub_download

REPOSITORY, VERSION = "open-perspective/open-perspective-api-scores", "v1.0"
FILES = {
    # one row per text
    "test": "main/test.parquet",
    "ood_datasets": "ood_datasets/test.parquet",
    "ood_time": "ood_time/test.parquet",
    # further inputs of the paper
    "composition": "paper/composition.parquet",
    "human_labels": "paper/human_labels.parquet",
    "helm": "paper/helm.parquet",
    "wikipedia": "paper/wikipedia.parquet",
}


def read(name, columns=None):
    folder = os.environ.get("OPENP_PAPER_DATA")
    path = Path(folder) / FILES[name] if folder else hf_hub_download(REPOSITORY, FILES[name], repo_type="dataset",
                                                                      revision=VERSION)
    return pl.read_parquet(path, columns=columns)
