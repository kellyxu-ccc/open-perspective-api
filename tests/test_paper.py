"""Runs the notebook with the results of the paper on small random scores in the released format."""
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from openperspective.attributes import ENGLISH_ONLY, LANGS, TARGETS

FOLDER = Path(__file__).parents[1] / "paper"
DOMAINS = ["Public multi-party discourse", "Microblogging & social networking", "Goal-oriented dialogue",
           "Blogs & reviews", "Entertainment & media", "Synthetic & constructed", "Professional & institutional",
           "Informational & news", "Other"]
MODELS = ["openp", "openp_nc", "openp_comm", "xlmr", "mmbert_base", "per_lang", "median"]


def scores(rng, n, targets=TARGETS):
    lang, domain = rng.choice(LANGS, n), rng.integers(0, len(DOMAINS), n)
    lang[: n // 2] = "en"
    d = {"uid": [str(i) for i in range(n)], "lang": lang, "domain": np.array(DOMAINS)[domain],
         "dataset": [f"set{i}" for i in domain], "perturbation": rng.random(n) < 0.1}
    for a in targets:
        y = rng.beta(1, 3, n)
        d[f"api_{a}"] = pl.Series(y).set(pl.Series((a in ENGLISH_ONLY) & (lang != "en")), None)
        for m in MODELS:
            d[f"{m}_{a}"] = np.clip(y + rng.normal(0, 0.03, n), 0, 1)
    for m in ("detoxify", "textdetox", "openp_comm_without_hindi"):
        d[f"{m}_TOXICITY"] = rng.random(n)
    return pl.DataFrame(d)


@pytest.fixture
def released(tmp_path):
    rng = np.random.default_rng(0)
    n = 20_000
    test = scores(rng, n)
    test = test.with_columns(over_256_tokens=pl.Series(rng.random(n) < 0.1), detected_lang="lang",
                             language_label="lang", in_openp_nc=pl.Series(rng.random(n) < 0.9),
                             in_openp_comm=pl.Series(rng.random(n) < 0.7))
    test.write_parquet(tmp_path / "test.parquet")
    scores(rng, 4_000).write_parquet(tmp_path / "heldout_datasets.parquet")
    scores(rng, 2_000, TARGETS[:15]).write_parquet(tmp_path / "heldout_time.parquet")
    test.group_by("dataset", "domain", "lang").agg(instances=pl.len(), perturbed=pl.col("perturbation").sum()).select(
        pl.lit("train").alias("split"), pl.all()).write_parquet(tmp_path / "composition.parquet")

    n = 1_200
    positive = rng.random(n) < 0.4
    names = ["api", "openp", "openp_nc", "openp_comm", "detoxify", "textdetox"]
    pl.DataFrame({"source": [f"s{i % 4}" for i in range(n)], "lang": ["en"] * n, "attribute": ["TOXICITY"] * n,
                  "held_out": [i % 4 == 3 for i in range(n)], "positive": positive,
                  **{f"{m}|TOXICITY": positive + rng.normal(0, 1, n) for m in names}}
                 ).write_parquet(tmp_path / "human_labels.parquet")

    x = rng.beta(np.repeat(np.arange(1, 6), 300), 6)
    pl.DataFrame({"model": np.repeat([f"m{i}" for i in range(5)], 300), "prompt": list(range(60)) * 25, "api": x,
                  "openp": x + 0.001, "api_2023": rng.random(1_500)}).write_parquet(tmp_path / "helm.parquet")
    pl.DataFrame({"removed": rng.random(400) < 0.3, "stratum": [0, 1] * 200, "stratum_size": [9_000, 1_000] * 200,
                  **{f"{s}_{a}": rng.random(400) for s in ("api", "openp") for a in ("TOXICITY", "SEVERE_TOXICITY")}}
                 ).write_parquet(tmp_path / "wikipedia.parquet")
    return tmp_path


def test_notebook(released, monkeypatch):
    monkeypatch.setenv("OPENP_PAPER_DATA", str(released))
    monkeypatch.setenv("OPENP_PAPER_TABLES", str(released / "tables"))
    monkeypatch.chdir(FOLDER)
    space = {}
    for cell in json.loads((FOLDER / "results.ipynb").read_text())["cells"]:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), space)
    tables = {p.stem: p.read_text().splitlines() for p in (released / "tables").glob("*.tex")}
    assert len(tables) == 10
    assert sum(line != r"\midrule" for line in tables["english_by_domain"]) == len(TARGETS)
    assert len(tables["language_by_domain"]) == len(LANGS)
    assert all(line.count("&") == 14 for line in tables["students"])
    assert not any("nan" in line or "None" in line for lines in tables.values() for line in lines)
