"""Agreement metrics.

mae, by_slice and ranking take a table with the Perspective API's scores in api_<attribute> and the predictions in
<attribute>, one row per text.
"""
import numpy as np
import polars as pl

MIN_ROWS = 50  # slices with fewer labelled texts are left out


def ranks(x):
    """Average ranks (ties share their mean rank), starting at 1."""
    _, inverse, counts = np.unique(np.asarray(x), return_inverse=True, return_counts=True)
    end = np.cumsum(counts)
    return ((end - counts + 1 + end) / 2)[inverse]


def spearman(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def auc(positive, score):
    """Area under the ROC curve."""
    positive = np.asarray(positive, dtype=bool)
    n1 = int(positive.sum())
    n0 = len(positive) - n1
    if not n1 or not n0:
        return float("nan")
    return float((ranks(score)[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def mae(d, attributes):
    """Pooled over the labelled (text, attribute) pairs."""
    err = [(d[t] - d[f"api_{t}"]).abs().drop_nulls() for t in attributes]
    n = sum(len(e) for e in err)
    return sum(float(e.sum()) for e in err) / n if n else None


def by_slice(d, attributes, column):
    """MAE per value of a column, with the mean ("macro") and the maximum ("worst"). Leaves out the domain "Other"."""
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
    """Agreement of the TOXICITY scores: Spearman's rho, AUC (positive: API score of at least 0.5), signed error."""
    t = d.filter(pl.col("api_TOXICITY").is_not_null())
    if t.height < MIN_ROWS:
        return None
    y, p = t["api_TOXICITY"].to_numpy(), t["TOXICITY"].to_numpy()
    bins = np.clip((y * 10).astype(int), 0, 9)
    return {"rows": t.height, "spearman": spearman(p, y), "auc": auc(y >= 0.5, p),
            "signed_error": float((p - y).mean()),
            "signed_error_by_score": {f"{b / 10:.1f}": float((p - y)[bins == b].mean()) for b in np.unique(bins)}}
