"""Case study: how often are toxic comments on Wikipedia talk pages removed by other users within a day?

Repeats an analysis of WikiConv (Hua et al., 2018, section 5) with the current Perspective API and OpenPerspectiveAPI.

Download first (about 26 GB, plus the raw files, which are large; "deletions" can also run on a few files at a time):
    convokit/   full.corpus.zip of every year of the English corpus in ConvoKit, 2001-2018, one name per year
    raw/        the wikiconv_en_*.jsonl files of https://figshare.com/articles/dataset/7376003

    python case_studies/wikipedia_removals.py comments --work wiki --convokit convokit
    python case_studies/wikipedia_removals.py deletions --work wiki --raw raw
    python case_studies/wikipedia_removals.py sample --work wiki --raw raw
    python -m openperspective.perspective_client wiki/texts.parquet --keys keys.txt --out wiki --languages hint
    python case_studies/wikipedia_removals.py score --work wiki
    python case_studies/wikipedia_removals.py analyze --work wiki

"sample" draws comments by strata of the 2018 score and oversamples high scores; "analyze" weights each comment by
(stratum size / sampled comments), so the results describe the whole corpus. A comment is removed if a user other than
its author deleted it within 24 hours. The thresholds make false positives and false negatives equally frequent on the
labels of the Jigsaw Toxic Comment Classification Challenge, with the current Perspective API's scores
(equal_error_threshold). Remove texts that are in the model's training data before "analyze"
(openperspective.dedup.DuplicateIndex).
"""
import argparse
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

DAY = 86400
THRESHOLDS = {"TOXICITY": 0.5727, "SEVERE_TOXICITY": 0.6416}
EDGES = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]  # strata of the 2018 TOXICITY score
# Rough removal rate per stratum; the sample is allocated by stratum size x sqrt(p (1 - p)).
EXPECTED = [0.001, 0.005, 0.02, 0.08, 0.2, 0.4, 0.5, 0.45, 0.35, 0.2, 0.1]


def equal_error_threshold(positive, score):
    """The threshold at which as many texts are flagged as are labelled positive."""
    return float(np.sort(np.asarray(score))[::-1][int(np.sum(positive)) - 1])


def comments(work, convokit):
    """Id and time of every comment. Times: ConvoKit read the UTC times as US Eastern; this is undone here."""
    for path in sorted(convokit.glob("*.zip")):
        rows = []
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith("utterances.jsonl") and "__MACOSX" not in n)
            for line in z.open(name):
                r = json.loads(line)
                rows.append((r["meta"].get("ancestor_id"), float((r["meta"].get("original") or r)["timestamp"])))
        d = pl.DataFrame(rows, schema={"id": pl.String, "time": pl.Float64}, orient="row")
        utc = pl.from_epoch(pl.col("time").cast(pl.Int64)).dt.replace_time_zone("UTC")
        local = utc.dt.convert_time_zone("America/New_York").dt.replace_time_zone(None)
        d = d.with_columns(time=local.dt.epoch("s").cast(pl.Float64))
        (work / "comments").mkdir(parents=True, exist_ok=True)
        d.write_parquet(work / "comments" / f"{path.stem}.parquet")


def seconds(timestamp):
    try:
        return datetime.strptime(timestamp[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    except (TypeError, ValueError):
        return None


def by_author(record):
    """Whether the user who made this change is among the authors of the comment ("id:name" entries)."""
    authors = record.get("authors") or ""
    authors = authors if isinstance(authors, str) else "|".join(authors)
    for c in "[]'\"":
        authors = authors.replace(c, "")
    authors = [a.strip() for a in authors.replace(",", "|").split("|")]
    user, name = str(record.get("user_id") or ""), str(record.get("user_text") or "")
    return (user != "" and user in [a.split(":")[0].strip() for a in authors]) or (
        name != "" and name in [a.split(":", 1)[-1].strip() for a in authors])


def deletions(work, raw):
    (work / "deletions").mkdir(parents=True, exist_ok=True)
    for path in sorted(raw.glob("wikiconv_en_*.jsonl")):
        out = work / "deletions" / f"{path.stem}.parquet"
        if out.exists():
            continue
        rows = []
        for line in open(path, encoding="utf-8"):
            if "DELETION" in line and (r := json.loads(line))["type"] == "DELETION":
                rows.append((r["id"], str(r.get("ancestor_id") or ""), seconds(r["timestamp"]), by_author(r)))
        schema = {"deletion": pl.String, "id": pl.String, "time": pl.Float64, "by_author": pl.Boolean}
        pl.DataFrame(rows, schema=schema, orient="row").write_parquet(out)


def allocate(size, n, minimum=500):
    """How many comments to draw from each stratum; a stratum that is too small is taken whole."""
    weight = {b: size[b] * np.sqrt(EXPECTED[b] * (1 - EXPECTED[b])) for b in size}
    out, open_strata = {}, set(size)
    while open_strata:
        total = sum(weight[b] for b in open_strata)
        full = [b for b in open_strata if n * weight[b] / total >= size[b]]
        if not full:
            out.update({b: min(size[b], max(minimum, int(n * weight[b] / total))) for b in open_strata})
            break
        for b in full:
            out[b] = size[b]
            n -= size[b]
            open_strata.discard(b)
    return out


def uid(text):
    return "wiki_" + hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:32]


def sample(work, raw, n, seed=20261228):
    rows = []
    for path in sorted(raw.glob("wikiconv_en_*.jsonl")):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            text = (r.get("cleaned_content") or "").strip()
            if r["type"] in ("ADDITION", "CREATION") and text and r.get("toxicity") is not None:
                rows.append((r["id"], float(r["toxicity"]), text))
    d = pl.DataFrame(rows, schema=["id", "toxicity_2018", "text"], orient="row")
    d = d.with_columns(stratum=pl.Series(np.digitize(d["toxicity_2018"].to_numpy(), EDGES)))
    size = dict(d.group_by("stratum").len().iter_rows())
    take = allocate(size, n)
    d = pl.concat([d.filter(pl.col("stratum") == b).sample(take[b], seed=seed + b) for b in sorted(size)])
    d = d.with_columns(stratum_size=pl.col("stratum").replace_strict(size, return_dtype=pl.Int64),
                       uid=pl.col("text").map_elements(uid, return_dtype=pl.String))
    d.drop("text").write_parquet(work / "sample.parquet")
    texts = d.select("uid", "text").unique("uid", maintain_order=True).with_columns(lang=pl.lit("en"))
    texts.write_parquet(work / "texts.parquet")


def score(work, model):
    from openperspective.inference import OpenPerspective

    texts = pl.read_parquet(work / "texts.parquet")
    scores = OpenPerspective(model, batch_size=256).score(texts["text"].to_list())
    columns = {f"openp_{a}": pl.Series([s[a] for s in scores]) for a in THRESHOLDS}
    texts.select("uid").with_columns(**columns).write_parquet(work / "openp.parquet")


def removed_within_a_day(all_comments, all_deletions):
    """all_comments: id, time; all_deletions: deletion, id, time, by_author -> id, removed."""
    d = all_deletions.unique("deletion").join(all_comments.rename({"time": "posted"}), on="id")
    d = d.filter(~pl.col("by_author") & (pl.col("time") - pl.col("posted")).is_between(0, DAY))
    return all_comments.select("id", removed=pl.col("id").is_in(d["id"].unique().implode()))


def removal_rates(d, resamples=1000, seed=0):
    """d: removed, stratum, stratum_size and <scorer>_<attribute> for the scorers api and openp."""
    d = d.with_columns(w=pl.col("stratum_size") / pl.len().over("stratum"))
    w, removed = d["w"].to_numpy(), d["removed"].to_numpy().astype(float)
    classes = {"all": np.ones(d.height)}
    for a, threshold in THRESHOLDS.items():
        for s in ("api", "openp"):
            classes[f"{s} {a}"] = (d[f"{s}_{a}"].to_numpy() >= threshold).astype(float)
    flagged = np.stack(list(classes.values()))
    rng = np.random.default_rng(seed)

    def rates(weights):
        return (flagged @ (weights * removed)) / (flagged @ weights)

    boot = np.stack([rates(w * rng.poisson(1, len(w))) for _ in range(resamples)])
    names, rate = list(classes), rates(w)
    out = {}
    for i, k in enumerate(names):
        interval = np.nanpercentile(boot[:, i], [2.5, 97.5]).tolist()
        out[k] = {"comments": int(flagged[i].sum()), "rate": float(rate[i]), "ci": interval}
    for a in THRESHOLDS:
        difference = boot[:, names.index(f"openp {a}")] - boot[:, names.index(f"api {a}")]
        out[f"openp - api {a}"] = {"ci": np.nanpercentile(difference, [2.5, 97.5]).tolist()}
    return out


def analyze(work):
    api = [json.loads(line) for line in open(work / "texts.jsonl", encoding="utf-8")]
    api = pl.DataFrame([(r["uid"], *(r["scores"][a] for a in THRESHOLDS)) for r in api if r["ok"]],
                       schema=["uid", *(f"api_{a}" for a in THRESHOLDS)], orient="row")
    removed = removed_within_a_day(pl.read_parquet(work / "comments" / "*.parquet"),
                                   pl.read_parquet(work / "deletions" / "*.parquet"))
    d = pl.read_parquet(work / "sample.parquet").join(api, on="uid")
    d = d.join(pl.read_parquet(work / "openp.parquet"), on="uid")
    result = removal_rates(d.join(removed, on="id"))
    (work / "removals.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["comments", "deletions", "sample", "score", "analyze"])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--convokit", type=Path)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--n", type=int, default=105_000, help="comments to sample")
    ap.add_argument("--model", default="open-perspective/open-perspective-api-mmbert-small")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    if a.step == "comments":
        comments(a.work, a.convokit)
    elif a.step == "deletions":
        deletions(a.work, a.raw)
    elif a.step == "sample":
        sample(a.work, a.raw, a.n)
    elif a.step == "score":
        score(a.work, a.model)
    else:
        analyze(a.work)


if __name__ == "__main__":
    main()
