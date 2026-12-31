"""Build train / val / test / heldout_datasets from texts and their Perspective API scores.

    python -m openperspective.prepare_data --texts texts/*.parquet --scores scores/*.jsonl --out data/v1 \
        --heldout hackernews oasst2 --eval-texts human_labels.parquet

Text files (parquet): uid, text, source, dataset, domain, and optionally
    lang      language of the text, used when the API did not detect a supported one
    group     texts that must not be separated (same thread, conversation, document, ...); default: each on its own
    base_uid  for a perturbed copy: the uid of its original
Score files: output of openperspective.perspective_client. Scores of one uid from several files are merged.

Steps
  1. Keep texts with a score in a supported language, one per text (exact copies are removed).
  2. Move the held-out datasets to heldout_datasets, and drop other rows of the same groups.
  3. Limit every source to --source-cap rows. Rows of thin cells (language x domain x TOXICITY decile with fewer than
     --thin rows) and rows with TOXICITY >= 0.5 are always kept. Perturbed copies are limited to --perturbed-share, and
     to originals that were kept.
  4. Draw test and validation by group. Groups of more than --big-group rows stay in train, since one of them would
     dominate the test set.
  5. Remove exact and near copies (MinHash, estimated Jaccard similarity >= 0.9) of evaluation texts: copies of
     --eval-texts from val, then copies of val, test, heldout_datasets and --eval-texts from train. The labelled texts
     in --eval-texts therefore have no copy in the data used for training or for choosing the checkpoint.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import polars as pl

from .attributes import LANGS, TARGETS
from .data import write_split
from .dedup import DuplicateIndex, exact_key

SEED = 20261203


def read_scores(paths, targets=TARGETS):
    """One row per scored uid: api_lang, forced (the language had to be declared), one column per target."""
    rows = {}
    for path in paths:
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # cut off when the job was killed
            if not r.get("ok"):
                continue
            row = rows.setdefault(r["uid"], {"uid": r["uid"], "api_lang": None, "forced": False})
            langs = r.get("detected") or r.get("langs") or []
            if row["api_lang"] is None and langs:
                row["api_lang"] = langs[0]
            row["forced"] = row["forced"] or "forced_lang" in r
            row.update({t: v for t, v in r["scores"].items() if t in targets})
    schema = {"uid": pl.String, "api_lang": pl.String, "forced": pl.Boolean, **{t: pl.Float32 for t in targets}}
    return pl.DataFrame(list(rows.values()), schema=schema)


def read_texts(paths):
    out = []
    for path in paths:
        d = pl.read_parquet(path)
        for name in ("lang", "group", "base_uid"):
            if name not in d.columns:
                d = d.with_columns(pl.lit(None, pl.String).alias(name))
        out.append(d.select("uid", "text", "source", "dataset", "domain",
                            *[pl.col(c).cast(pl.String) for c in ("lang", "group", "base_uid")]))
    d = pl.concat(out)
    assert d["uid"].n_unique() == d.height, "uids must be unique"
    d = d.with_columns(perturbation=pl.col("base_uid").is_not_null(), group=pl.coalesce("group", "uid"))
    # a perturbed copy belongs to the group of its original
    base = d.select(base_uid="uid", base_group="group")
    d = d.join(base, on="base_uid", how="left", maintain_order="left")
    return d.with_columns(group=pl.coalesce("base_group", "group")).drop("base_group")


def draw(column, seed):
    """A reproducible uniform number in [0, 1) for each distinct value of a column."""

    def one(value):
        return int.from_bytes(hashlib.blake2b(f"{seed}|{value}".encode(), digest_size=8).digest(), "big") / 2**64

    values = column.unique()
    table = pl.DataFrame({"k": values, "u": [one(v) for v in values]}, schema={"k": pl.String, "u": pl.Float64})
    return column.to_frame("k").join(table, on="k", how="left", maintain_order="left")["u"]


def limit_sources(d, cap, thin, perturbed_share, seed):
    """Step 3."""
    copies, d = d.filter("perturbation"), d.filter(~pl.col("perturbation"))
    decile = (pl.col("TOXICITY") * 10).floor().clip(0, 9)
    d = d.with_columns(protected=(pl.len().over("lang", "domain", decile) < thin) | (pl.col("TOXICITY") >= 0.5))
    # fill each source with its protected rows first, then with whole groups in random order
    d = d.with_columns(_u=draw(d["group"], seed)).sort("source", pl.col("protected").not_(), "_u", "uid")
    d = d.filter(pl.col("protected") | (pl.int_range(pl.len()).over("source") < cap)).drop("protected", "_u")
    copies = copies.filter(pl.col("base_uid").is_in(d["uid"].implode()))
    n = round(d.height * perturbed_share / (1 - perturbed_share))
    copies = copies.with_columns(_u=draw(copies["uid"], seed + 1)).sort("_u").head(n).drop("_u")
    return pl.concat([d, copies])


def assign_splits(d, test_share, val_share, big_group, seed):
    """Step 4."""
    u = draw(d["group"], seed + 2)
    return d.with_columns(_u=u, _n=pl.len().over("group")).with_columns(
        split=pl.when(pl.col("_n") > big_group).then(pl.lit("train"))
        .when(pl.col("_u") < test_share).then(pl.lit("test"))
        .when(pl.col("_u") < test_share + val_share).then(pl.lit("val"))
        .otherwise(pl.lit("train"))).drop("_u", "_n")


_INDEX = None


def _start(texts):
    global _INDEX
    _INDEX = DuplicateIndex(texts)


def _is_copy(texts):
    return [_INDEX.contains(t) for t in texts]


def copies_of(texts, references, workers):
    """Step 5: for each text, whether it is a copy of a reference text."""
    parts = [texts[i:i + 2000] for i in range(0, len(texts), 2000)]
    if workers <= 1:
        _start(references)
        return [x for p in parts for x in _is_copy(p)]
    with mp.Pool(workers, initializer=_start, initargs=(references,)) as pool:
        return [x for r in pool.imap(_is_copy, parts) for x in r]


def build(texts, scores, heldout=(), eval_texts=(), source_cap=1_600_000, thin=50_000, perturbed_share=0.014,
          test_share=0.01, val_share=0.02, big_group=5_000, workers=1, seed=SEED):
    """Returns ({split: rows}, row counts after each step)."""
    count = {"texts": texts.height}
    d = texts.join(scores, on="uid", how="inner", maintain_order="left").filter(pl.col("TOXICITY").is_not_null())
    known = pl.col("api_lang").is_in(LANGS) & ~pl.col("forced")
    d = d.with_columns(lang=pl.when(known).then("api_lang").otherwise("lang")).filter(pl.col("lang").is_in(LANGS))
    d = d.with_columns(lid=pl.when("forced").then(pl.lit("other")).otherwise("lang")).drop("api_lang", "forced")
    count["scored"] = d.height
    d = d.with_columns(_k=pl.col("text").map_elements(exact_key, return_dtype=pl.String))
    d = d.sort("perturbation", maintain_order=True).unique("_k", keep="first", maintain_order=True).drop("_k")
    count["unique"] = d.height

    is_held = pl.col("dataset").is_in(list(heldout))
    held = d.filter(is_held & ~pl.col("perturbation"))
    missing = set(heldout) - set(held["dataset"])
    assert not missing, f"no rows for the held-out datasets {sorted(missing)}"
    d = d.filter(~is_held & ~pl.col("group").is_in(held["group"].unique().implode()))
    d = limit_sources(d, source_cap, thin, perturbed_share, seed)
    count["after_source_cap"] = d.height
    d = assign_splits(d, test_share, val_share, big_group, seed)

    splits = {s: d.filter(pl.col("split") == s).drop("split") for s in ("train", "val", "test")}
    splits["heldout_datasets"] = held

    def remove_copies(split, references):
        copy = pl.Series(copies_of(splits[split]["text"].to_list(), references, workers), dtype=pl.Boolean)
        count[f"{split}_copies_of_evaluation_texts"] = int(copy.sum())
        splits[split] = splits[split].filter(~copy)

    if eval_texts:
        remove_copies("val", list(eval_texts))
    evaluated = [t for s in ("val", "test", "heldout_datasets") for t in splits[s]["text"]]
    remove_copies("train", evaluated + list(eval_texts))
    count.update({s: x.height for s, x in splits.items()})
    return splits, count


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--texts", nargs="+", type=Path, required=True)
    ap.add_argument("--scores", nargs="+", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--heldout", nargs="*", default=[], help="datasets that are never trained on")
    ap.add_argument("--eval-texts", nargs="*", type=Path, default=[],
                    help="parquet files with a text column, e.g. labelled test sets, to keep out of train and val")
    ap.add_argument("--source-cap", type=int, default=1_600_000)
    ap.add_argument("--thin", type=int, default=50_000)
    ap.add_argument("--perturbed-share", type=float, default=0.014)
    ap.add_argument("--test-share", type=float, default=0.01)
    ap.add_argument("--val-share", type=float, default=0.02)
    ap.add_argument("--big-group", type=int, default=5_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} already exists")
    extra = [t for p in a.eval_texts for t in pl.read_parquet(p, columns=["text"])["text"]]
    splits, count = build(read_texts(a.texts), read_scores(a.scores), a.heldout, extra, a.source_cap, a.thin,
                          a.perturbed_share, a.test_share, a.val_share, a.big_group, a.workers, a.seed)
    for name, rows in splits.items():
        if rows.height:
            write_split(a.out / name, rows, TARGETS)
    settings = {k: v for k, v in vars(a).items() if k not in ("texts", "scores", "out", "eval_texts", "workers")}
    manifest = {"targets": TARGETS, "settings": settings, "rows": count}
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(count, indent=1))


if __name__ == "__main__":
    main()
