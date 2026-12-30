"""Agreement with the Perspective API on a split.

    python -m openperspective.evaluate --data data/v1 --split test --pred pred/research.parquet --out report.json
    python -m openperspective.evaluate --data data/v1 --split test --median --out median.json

MAE pools the labelled (text, attribute) pairs of an attribute group. "by_language", "by_domain" and "by_dataset" give
it per slice, for slices with at least 50 labelled texts; "macro" is their mean and "worst" their maximum. Texts of the
domain "Other" are left out of the domain results. For TOXICITY, also Spearman's rho, AUC (positive: the API's score is
at least 0.5) and the signed error (mean of model - API), overall and per 0.1-wide bin of the API's score. --langs
restricts the evaluation, e.g. to the languages of a baseline.

--median evaluates the text-free baseline: the median train score of the text's language and domain, or of its language
if the pair has no training data.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from .attributes import GROUPS
from .data import Split, read_targets
from .metrics import auc, spearman

MIN_ROWS = 50


def frame(split, targets):
    y = np.asarray(split.y)
    return split.rows().with_columns(**{f"api_{t}": pl.Series(y[:, j]).fill_nan(None) for j, t in enumerate(targets)})


def median_predictions(train, d, targets):
    out = d.select("uid", "lang", "domain")
    for t in targets:
        x = train.filter(pl.col(f"api_{t}").is_not_null())
        pair = x.group_by("lang", "domain").agg(_p=pl.col(f"api_{t}").median())
        lang = x.group_by("lang").agg(_l=pl.col(f"api_{t}").median())
        out = out.join(pair, on=["lang", "domain"], how="left", maintain_order="left")
        out = out.join(lang, on="lang", how="left", maintain_order="left")
        out = out.with_columns(pl.coalesce("_p", "_l").alias(t)).drop("_p", "_l")
    return out.drop("lang", "domain")


def mae(d, attributes):
    """Pooled over the labelled (text, attribute) pairs."""
    err = [(d[t] - d[f"api_{t}"]).abs().drop_nulls() for t in attributes]
    n = sum(len(e) for e in err)
    return sum(float(e.sum()) for e in err) / n if n else None


def by_slice(d, attributes, column):
    out = {}
    labelled = d.filter(pl.any_horizontal(pl.col(f"api_{t}").is_not_null() for t in attributes))
    for (name,), rows in labelled.group_by([column]):
        if name is not None and rows.height >= MIN_ROWS and not (column == "domain" and name == "Other"):
            out[name] = mae(rows, attributes)
    if not out:
        return None
    values = list(out.values())
    return {"macro": float(np.mean(values)), "worst": max(values), "values": dict(sorted(out.items()))}


def ranking(d):
    t = d.filter(pl.col("api_TOXICITY").is_not_null())
    if t.height < MIN_ROWS:
        return None
    y, p = t["api_TOXICITY"].to_numpy(), t["TOXICITY"].to_numpy()
    bins = np.clip((y * 10).astype(int), 0, 9)
    return {"rows": t.height, "spearman": spearman(p, y), "auc": auc(y >= 0.5, p),
            "signed_error": float((p - y).mean()),
            "signed_error_by_score": {f"{b / 10:.1f}": float((p - y)[bins == b].mean()) for b in np.unique(bins)}}


def evaluate(d, attributes):
    """d: rows with api_<attribute> and the predictions in <attribute>."""
    groups = {g: [t for t in members if t in attributes] for g, members in GROUPS.items()}
    groups = {"all": attributes, **{g: m for g, m in groups.items() if m}}
    report = {"rows": d.height, "mae": {g: mae(d, m) for g, m in groups.items()},
              "mae_perturbed": {g: mae(d.filter("perturbation"), m) for g, m in groups.items()},
              "attributes": {t: mae(d, [t]) for t in attributes}}
    for name, column in (("by_language", "lang"), ("by_domain", "domain"), ("by_dataset", "dataset")):
        report[name] = {g: by_slice(d, m, column) for g, m in groups.items()}
    report["toxicity"] = ranking(d)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="test")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--pred", type=Path, help="output of openperspective.predict")
    what.add_argument("--median", action="store_true")
    ap.add_argument("--langs", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    targets = read_targets(a.data)
    d = frame(Split(a.data / a.split), targets)
    if a.median:
        pred = median_predictions(frame(Split(a.data / "train"), targets), d, targets)
    else:
        pred = pl.read_parquet(a.pred)
    attributes = [t for t in targets if t in pred.columns]
    n = d.height
    d = d.join(pred.select("uid", *attributes), on="uid", how="inner", maintain_order="left")
    assert d.height == n, "the predictions do not cover every row of the split"
    if a.langs:
        d = d.filter(pl.col("lang").is_in(a.langs))
    report = evaluate(d, attributes)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({"rows": report["rows"], "mae": report["mae"], "toxicity": report["toxicity"]}))


if __name__ == "__main__":
    main()
