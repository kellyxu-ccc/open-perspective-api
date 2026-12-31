"""The calculations behind the paper's tables: one function per table, which returns a DataFrame of unrounded numbers.

The rows and columns are those of the table in the paper; latex.py formats them. A missing value (null) means that
there are too few texts. Inputs are the files of load.py. The metrics are in openperspective/metrics.py: MAE pools the
labelled (text, attribute) pairs; "macro" is the unweighted mean over languages, domains or datasets, "worst" their
maximum.
"""
import numpy as np
import polars as pl

from openperspective.attributes import GROUPS, TARGETS
from openperspective.evaluate_human import evaluate as human_agreement
from openperspective.metrics import MIN_ROWS, by_slice, mae, ranking

LANGS = "en ar cs de es fr hi hi-Latn id it ja ko nl pl pt ru sv zh".split()
DOMAINS = ["Public multi-party discourse", "Microblogging & social networking", "Goal-oriented dialogue",
           "Blogs & reviews", "Entertainment & media", "Synthetic & constructed", "Professional & institutional",
           "Informational & news"]
TOXICITY = GROUPS["toxicity"]
NOT_DIVISIVE = [a for a in TARGETS if a not in GROUPS["divisive"]]  # the held-out time period has no divisive scores

STUDENTS = ["median", "xlmr", "openp", "mmbert_base", "per_lang"]
VARIANTS = ["openp", "openp_nc", "openp_comm"]
CLASSIFIERS = {"detoxify": "en es fr it pt ru".split(),
               "textdetox": "ar de en es fr hi hi-Latn it ja ru zh".split()}  # the languages that they support


def scores_of(d, model):
    """The rows with the API's scores in api_<attribute> and those of one model in <attribute>."""
    own = {a: f"{model}_{a}" for a in TARGETS if f"{model}_{a}" in d.columns}
    keep = [c for c in d.columns if c.startswith("api_") or c in ("uid", "dataset", "domain", "lang", "perturbation")]
    return d.select(*keep, **{a: pl.col(c) for a, c in own.items()})


# ------------------------------------------------------------------------------------------------------------- the data

def main_data(composition):
    """Train, validation and test texts of the main model; not the web texts that only the commercial variant uses."""
    return composition.filter((pl.col("subset") == "main") & pl.col("in_research"))


def data_by_language_and_domain(composition):
    """Table 1. Number of datasets, then of instances per language; rows "total" and "percent"."""
    d = main_data(composition)
    columns = DOMAINS + ["Other"]
    count = {(lang, c): n for lang, c, n in d.group_by("lang", "domain").agg(pl.col("instances").sum()).rows()}
    total = d["instances"].sum()
    by_domain = [sum(count.get((lang, c), 0) for lang in LANGS) for c in columns]
    datasets = [d.filter(pl.col("domain") == c)["dataset"].n_unique() for c in columns]
    rows = [["datasets", *datasets, d["dataset"].n_unique(), None]]
    for lang in LANGS:
        n = [count.get((lang, c)) for c in columns]
        in_language = sum(x or 0 for x in n)
        rows.append([lang, *n, in_language, 100 * in_language / total])
    rows += [["total", *by_domain, total, 100], ["percent", *[100 * n / total for n in by_domain], 100, None]]
    return pl.DataFrame(rows, schema=["language", *columns, "total", "percent"], orient="row", strict=False,
                        infer_schema_length=None)


def datasets_by_domain(composition):
    """Table 8. Datasets, instances, and languages with at least 1% of them; includes the held-out datasets."""
    d = pl.concat([main_data(composition), composition.filter(pl.col("subset") == "ood_datasets")])
    rows = []
    for c in DOMAINS + ["Other"]:
        x = d.filter(pl.col("domain") == c)
        n = x["instances"].sum()
        by_language = x.group_by("lang").agg(pl.col("instances").sum())["instances"]
        rows.append([c, x["dataset"].n_unique(), n, int((by_language >= 0.01 * n).sum())])
    rows.append(["total", d["dataset"].n_unique(), d["instances"].sum(), d["lang"].n_unique()])
    return pl.DataFrame(rows, schema=["domain", "datasets", "instances", "languages"], orient="row")


# ----------------------------------------------------------------------------------- agreement with the Perspective API

AGREEMENT = ["all", "perturbed", "toxicity_language_macro", "toxicity_language_worst", "toxicity_domain_macro",
             "toxicity_domain_worst", "sexual_macro", "sexual_worst", "bridging_macro", "bridging_worst",
             "divisive_macro", "divisive_worst"]
OUT_OF_DISTRIBUTION = ["ood_datasets", "ood_time"]


def agreement(d):
    """MAE overall and on perturbed texts, then macro and worst per attribute group (columns AGREEMENT)."""
    out = [mae(d, TARGETS), mae(d.filter("perturbation"), TARGETS)]
    for group, column in (("toxicity", "lang"), ("toxicity", "domain"), ("sexual_romantic", "domain"),
                          ("bridging", "domain"), ("divisive", "domain")):
        s = by_slice(d, GROUPS[group], column)
        out += [s["macro"], s["worst"]]
    return out


def out_of_distribution(ood_datasets, ood_time, model):
    """Macro MAE over the held-out datasets, and MAE on the held-out time period."""
    return [by_slice(scores_of(ood_datasets, model), TARGETS, "dataset")["macro"],
            mae(scores_of(ood_time, model), NOT_DIVISIVE)]


def students(test, ood_datasets, ood_time):
    """Table 2. MAE of the text-free baseline, our model and its ablations."""
    rows = [[m, *agreement(scores_of(test, m)), *out_of_distribution(ood_datasets, ood_time, m)] for m in STUDENTS]
    return pl.DataFrame(rows, schema=["model", *AGREEMENT, *OUT_OF_DISTRIBUTION], orient="row")


def open_classifiers(test, ood_datasets):
    """Table 3. Agreement with the API's TOXICITY, on the languages that each open classifier supports."""
    rows = []
    for classifier, langs in CLASSIFIERS.items():
        for m in (classifier, "openp"):
            r = [ranking(scores_of(d.filter(pl.col("lang").is_in(langs)), m)) for d in (test, ood_datasets)]
            rows.append([classifier, len(langs), m, *[x[metric] for x in r for metric in ("spearman", "auc")]])
    return pl.DataFrame(rows, schema=["languages_of", "languages", "model", "test_spearman", "test_auc",
                                      "heldout_spearman", "heldout_auc"], orient="row")


# ------------------------------------------------------------------------------------------ agreement with human labels

def human_labels(human):
    """Table 4. Macro AUC with a 95% interval, and the difference from the API with its paired 95% interval.

    Each source is scored with the attribute closest to what was annotated (column "attribute").
    """
    r = human_agreement(human.filter(~pl.col("held_out")), ["api", *VARIANTS], [(m, "api") for m in VARIANTS])
    rows = []
    for m, x in r["macro"].items():
        pair = r["pairs"].get(f"{m} - api", {"difference": None, "ci": [None, None]})
        rows.append([m, len(r["sources"]), x["auc"], *x["ci"], pair["difference"], *pair["ci"]])
    return pl.DataFrame(rows, schema=["model", "sources", "auc", "low", "high", "difference", "difference_low",
                                      "difference_high"], orient="row")


def human_label_sources(human):
    """Table 9. What the annotators of each source labelled, the attribute compared with it, and AUC per source."""
    r = human_agreement(human, ["api", "openp"], resamples=1)["sources"]
    about = {s: rest for s, *rest in human.select("source", "name", "construct", "held_out").unique().rows()}
    rows = [[s, *about[s], x["attribute"], x["rows"], x["positive"], x["auc"]["api"], x["auc"]["openp"]]
            for s, x in r.items()]
    d = pl.DataFrame(rows, schema=["source", "name", "construct", "held_out", "attribute", "instances", "positive",
                                   "api_auc", "openp_auc"], orient="row")
    return d.sort("held_out", "attribute", pl.len().over("held_out", "construct"), "construct",
                  pl.col("name").str.to_lowercase(), descending=[False, False, True, False, False])


# ------------------------------------------------------------------------------------ languages, domains and attributes

def toxicity_by_language(test):
    """Table 5. MAE of the toxicity attributes: over all texts, mean over languages, per language."""
    d, rows = scores_of(test, "openp"), []
    for a in TOXICITY:
        values = [mae(d.filter(pl.col("lang") == lang), [a]) for lang in LANGS]
        rows.append([a, mae(d, [a]), float(np.mean(values)), *values])
    return pl.DataFrame(rows, schema=["attribute", "micro", "macro", *LANGS], orient="row")


def toxicity_by_domain(test):
    """Table 6. MAE of the toxicity attributes: mean over domains, per domain."""
    d, rows = scores_of(test, "openp"), []
    for a in TOXICITY:
        values = [mae(d.filter(pl.col("domain") == c), [a]) for c in DOMAINS]
        rows.append([a, float(np.mean(values)), *values])
    return pl.DataFrame(rows, schema=["attribute", "macro", *DOMAINS], orient="row")


def english_by_domain(test):
    """Table 7. MAE of all attributes on English texts: over all texts, per domain."""
    d, rows = scores_of(test, "openp").filter(pl.col("lang") == "en"), []
    for group, attributes in GROUPS.items():
        for a in attributes:
            rows.append([group, a, mae(d, [a]), *[mae(d.filter(pl.col("domain") == c), [a]) for c in DOMAINS]])
    return pl.DataFrame(rows, schema=["group", "attribute", "micro", *DOMAINS], orient="row")


def toxicity_by_language_and_domain(test):
    """Table 10. MAE pooled over the toxicity attributes; null for fewer than 50 texts."""
    d, cell = scores_of(test, "openp"), {}
    for (lang, domain), x in d.group_by("lang", "domain"):
        cell[lang, domain] = mae(x, TOXICITY) if x.height >= MIN_ROWS else None
    return pl.DataFrame([[lang, *[cell.get((lang, c)) for c in DOMAINS]] for lang in LANGS],
                        schema=["language", *DOMAINS], orient="row", infer_schema_length=None)


# ------------------------------------------------------------------------------------------------------- model variants

def variants(test, ood_datasets, ood_time, human):
    """Table 11. The columns of Table 2 and AUC against human labels, on the full test set; then MAE of the two less
    restricted variants on the test texts of the datasets that they may use."""
    auc = human_agreement(human.filter(~pl.col("held_out")), VARIANTS, resamples=1)["macro"]
    rows = [["full", m, test.height, *agreement(scores_of(test, m)), *out_of_distribution(ood_datasets, ood_time, m),
             auc[m]["auc"]] for m in VARIANTS]
    for m, column in (("openp_nc", "in_nc"), ("openp_comm", "in_comm")):
        own = test.filter(column)
        rows.append(["own", m, own.height, *agreement(scores_of(own, m)), None, None, None])
    return pl.DataFrame(rows, schema=["test_set", "model", "instances", *AGREEMENT, *OUT_OF_DISTRIBUTION, "human_auc"],
                        orient="row", infer_schema_length=None)


# ------------------------------------------------------------------------------------------- numbers quoted in the text

def toxicity_agreement(test, ood_datasets, ood_time):
    """TOXICITY only: MAE of our model and the text-free baseline, Spearman's rho, share of texts at .5 or higher."""
    rows = []
    for name, d in (("test", test), ("ood_datasets", ood_datasets), ("ood_time", ood_time)):
        errors = [mae(scores_of(d, m), ["TOXICITY"]) for m in ("openp", "median")]
        rows.append([name, d.height, *errors, ranking(scores_of(d, "openp"))["spearman"],
                     float((d["api_TOXICITY"] >= 0.5).mean())])
    return pl.DataFrame(rows, schema=["texts", "instances", "mae", "median_baseline_mae", "spearman", "share_toxic"],
                        orient="row")


def attributes_worse_than(test, model, other):
    """Attributes on which a model has a higher error than another one."""
    a, b = scores_of(test, model), scores_of(test, other)
    return [t for t in TARGETS if mae(a, [t]) > mae(b, [t])]


def signed_error(test):
    """Mean of model - API for TOXICITY, overall and per 0.1-wide bin of the API's score."""
    r = ranking(scores_of(test, "openp"))
    return pl.DataFrame([["all", r["signed_error"]], *r["signed_error_by_score"].items()],
                        schema=["api_score", "signed_error"], orient="row")


def long_texts(test):
    """TOXICITY error and mean score of the texts that are longer than the model's 256 tokens, and of the others."""
    rows = []
    long = pl.col("over_256_tokens")
    for name, x in (("over 256 tokens", test.filter(long)), ("others", test.filter(~long))):
        rows.append([name, x.height / test.height, mae(scores_of(x, "openp"), ["TOXICITY"]), x["api_TOXICITY"].mean()])
    return pl.DataFrame(rows, schema=["texts", "share", "mae", "mean_score"], orient="row")


def hindi(test):
    """TOXICITY MAE on Hindi, with and without the web texts added for the commercial variant."""
    models = ["openp", "openp_comm", "openp_comm_without_hindi"]
    rows = [[lang, *[mae(scores_of(test.filter(pl.col("lang") == lang), m), ["TOXICITY"]) for m in models]]
            for lang in ("hi-Latn", "hi")]
    return pl.DataFrame(rows, schema=["language", *models], orient="row")
