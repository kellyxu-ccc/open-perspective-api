"""On-disk layout of a split, memory-mapped so that all GPUs and data-loader workers share one copy:

    text.arrow     the texts                                     (Arrow IPC file, one column)
    y.npy          float32, rows x attributes, NaN = no score    (order: ../manifest.json "targets")
    lang.npy       int8, index into LANGS
    lid.npy        int8, target of the language head, index into LID_CLASSES
    rows.parquet   uid, source, dataset, domain, lang, perturbation
"""
import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import torch

from .attributes import LANGS, LID_CLASSES

CLIP = (0.005, 0.995)
ROW_COLUMNS = ["uid", "source", "dataset", "domain", "lang", "perturbation"]


def write_split(folder, df, targets):
    """df: ROW_COLUMNS, text, lid (language-head label) and one column per target (null = no score)."""
    folder = Path(folder)
    folder.mkdir(parents=True)
    schema = pa.schema([("text", pa.large_string())])
    with pa.OSFile(str(folder / "text.arrow"), "wb") as f, pa.ipc.new_file(f, schema) as w:
        for part in df.select("text").iter_slices(1_000_000):
            w.write_table(part.to_arrow().cast(schema))
    y = df.select(pl.col(t).cast(pl.Float32).fill_null(float("nan")) for t in targets).to_numpy()
    np.save(folder / "y.npy", np.ascontiguousarray(y, dtype=np.float32))
    for name, col, classes in (("lang", "lang", LANGS), ("lid", "lid", LID_CLASSES)):
        index = df[col].replace_strict({c: i for i, c in enumerate(classes)}, return_dtype=pl.Int8)
        np.save(folder / f"{name}.npy", index.to_numpy())
    df.select(ROW_COLUMNS).write_parquet(folder / "rows.parquet")


def read_targets(data):
    return json.loads((Path(data) / "manifest.json").read_text())["targets"]


class Split(torch.utils.data.Dataset):
    def __init__(self, folder):
        self.dir = Path(folder)
        self.text = pa.ipc.open_file(pa.memory_map(str(self.dir / "text.arrow"))).read_all().column("text")
        self.starts = np.cumsum([0] + [len(c) for c in self.text.chunks])
        self.y = np.load(self.dir / "y.npy", mmap_mode="r")
        self.lang = np.load(self.dir / "lang.npy", mmap_mode="r")
        self.lid = np.load(self.dir / "lid.npy", mmap_mode="r")
        assert len(self.text) == len(self.y) == len(self.lang) == len(self.lid)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return i  # Collate reads the rows

    def text_at(self, i):
        c = int(np.searchsorted(self.starts, i, side="right")) - 1
        return self.text.chunks[c][int(i - self.starts[c])].as_py()

    def lengths(self):
        return pc.utf8_length(self.text).to_numpy()

    def rows(self):
        return pl.read_parquet(self.dir / "rows.parquet")


class Collate:
    def __init__(self, split, tokenizer, max_length):
        self.split, self.tokenizer, self.max_length = split, tokenizer, max_length

    def __call__(self, idx):
        idx = np.asarray(idx)
        enc = self.tokenizer([self.split.text_at(i) for i in idx], truncation=True, max_length=self.max_length,
                             padding=True, return_tensors="pt")
        y = np.asarray(self.split.y[idx], dtype=np.float32)
        mask = ~np.isnan(y)
        return {
            "input_ids": enc.input_ids,
            "attention_mask": enc.attention_mask,
            "y": torch.from_numpy(np.clip(np.nan_to_num(y, nan=0.5), *CLIP)),
            "mask": torch.from_numpy(mask),
            "lang": torch.from_numpy(np.asarray(self.split.lang[idx], dtype=np.int64)),
            "lid": torch.from_numpy(np.asarray(self.split.lid[idx], dtype=np.int64)),
            "idx": torch.from_numpy(idx),
        }


def loader(split, tokenizer, order, batch, max_length, workers=0):
    return torch.utils.data.DataLoader(split, sampler=list(map(int, order)), batch_size=batch, num_workers=workers,
                                       collate_fn=Collate(split, tokenizer, max_length))
