"""Agreement with human labels: AUC per source, its mean over sources, and paired differences between models.

    python -m openperspective.evaluate_human labels.parquet --models api openp detoxify --pairs openp:api

labels.parquet, one row per text: source, positive (the human label), and <model>|<attribute> score columns. Use only
texts that have no exact or near copy in the training or validation data (openperspective.prepare_data --eval-texts, or
openperspective.dedup.DuplicateIndex).

Each source is scored with the attribute closest to what was annotated (column "attribute"; default TOXICITY). The paper
uses IDENTITY_ATTACK for hate speech and TOXICITY for all other labels, including "offensive": that label often covers
swearing that is not aimed at anyone, which INSULT does not. Models without the attribute are scored with their
TOXICITY. Sources need at least 30 positive texts. Confidence intervals: 1,000 bootstrap resamples within the positive
and negative texts of each source, the same resamples for all models, so that differences are paired.
"""
import argparse
import json

import numpy as np
import polars as pl

from .metrics import auc

MIN_POSITIVE = 30


def interval(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def evaluate(d, models, pairs=(), resamples=1000, seed=20261203):
    if "attribute" not in d.columns:
        d = d.with_columns(attribute=pl.lit("TOXICITY"))
    rng = np.random.default_rng(seed)
    value, boot, sources = {m: [] for m in models}, {m: [] for m in models}, {}
    for (source,), g in sorted(d.group_by(["source"])):
        attribute = g["attribute"][0]
        columns = {m: c if (c := f"{m}|{attribute}") in g.columns else f"{m}|TOXICITY" for m in models}
        g = g.drop_nulls(list(columns.values()))  # every model on the same texts
        y = g["positive"].to_numpy().astype(bool)
        pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
        if len(pos) < MIN_POSITIVE or not len(neg):
            continue
        draws = [np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(resamples)]
        sources[source] = {"attribute": attribute, "rows": g.height, "positive": len(pos), "auc": {}}
        for m, c in columns.items():
            s = g[c].to_numpy()
            sources[source]["auc"][m] = auc(y, s)
            value[m].append(sources[source]["auc"][m])
            boot[m].append([auc(y[i], s[i]) for i in draws])
    if not sources:
        raise SystemExit(f"no source has {MIN_POSITIVE} positive texts")
    mean = {m: np.mean(boot[m], axis=0) for m in models}
    out = {"sources": sources,
           "macro": {m: {"auc": float(np.mean(value[m])), "ci": interval(mean[m])} for m in models}, "pairs": {}}
    for a, b in pairs:
        out["pairs"][f"{a} - {b}"] = {"difference": float(np.mean(value[a]) - np.mean(value[b])),
                                      "ci": interval(mean[a] - mean[b])}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="*", default=[], help="a:b gives the difference a - b")
    ap.add_argument("--langs", nargs="+")
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--out")
    a = ap.parse_args()
    d = pl.read_parquet(a.labels)
    if a.langs:
        d = d.filter(pl.col("lang").is_in(a.langs))
    r = evaluate(d, a.models, [p.split(":") for p in a.pairs], a.resamples)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(r, f, indent=1)
    print(json.dumps({"sources": len(r["sources"]), "macro": r["macro"], "pairs": r["pairs"]}, indent=1))


if __name__ == "__main__":
    main()
