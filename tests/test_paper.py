"""The results of the paper, on small random scores in the released format (no download)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from openperspective.attributes import ENGLISH_ONLY, LANGS, TARGETS

FOLDER = Path(__file__).parents[1] / "paper"
sys.path.insert(0, str(FOLDER))
import analysis  # noqa: E402
import latex  # noqa: E402
import load  # noqa: E402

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
            x = pl.Series(np.clip(y + rng.normal(0, 0.03, n), 0, 1))
            d[f"{m}_{a}"] = x.set(pl.Series((a in ENGLISH_ONLY) & (lang != "en")), None)
    for m in ("detoxify", "textdetox", "openp_comm_without_hindi"):
        d[f"{m}_TOXICITY"] = rng.random(n)
    return pl.DataFrame(d)


@pytest.fixture(scope="module")
def released(tmp_path_factory):
    folder, rng, n = tmp_path_factory.mktemp("released"), np.random.default_rng(0), 20_000
    tables = {"ood_datasets": scores(rng, 4_000), "ood_time": scores(rng, 2_000, TARGETS[:15])}
    test = scores(rng, n).with_columns(
        over_256_tokens=pl.Series(rng.random(n) < 0.1), detected_lang="lang", language_label="lang", in_research=True,
        in_nc=pl.Series(rng.random(n) < 0.9), in_comm=pl.Series(rng.random(n) < 0.7))
    tables["test"] = test
    uses = ["in_research", "in_nc", "in_comm"]
    count = [pl.len().cast(pl.Int64).alias("instances"), pl.col("perturbation").sum().cast(pl.Int64).alias("perturbed")]
    main = test.group_by("dataset", "domain", "lang", *uses).agg(count).with_columns(subset=pl.lit("main"))
    held = tables["ood_datasets"].group_by("dataset", "domain", "lang").agg(count).with_columns(
        *[pl.lit(False).alias(c) for c in uses], subset=pl.lit("ood_datasets"), dataset="held " + pl.col("dataset"))
    # web texts that only the commercial variant uses: they must not be counted
    web = main.head(1).with_columns(dataset=pl.lit("web"), in_research=False, in_nc=False, in_comm=True,
                                    instances=pl.lit(10**9, dtype=pl.Int64))
    tables["composition"] = pl.concat([main, web, held], how="diagonal").with_columns(split=pl.lit("train"))

    n = 1_200
    positive = rng.random(n) < 0.4
    names = ["api", "openp", "openp_nc", "openp_comm"]
    tables["human_labels"] = pl.DataFrame(
        {"source": [f"s_{i % 4}" for i in range(n)], "lang": ["en"] * n, "name": [f"S & {i % 4}" for i in range(n)],
         "construct": ["Offensive language"] * n,
         "attribute": ["TOXICITY"] * n, "held_out": [i % 4 == 3 for i in range(n)], "positive": positive,
         **{f"{m}|TOXICITY": positive + rng.normal(0, 1, n) for m in names}})
    x = rng.beta(np.repeat(np.arange(1, 6), 300), 6)
    tables["helm"] = pl.DataFrame({"model": np.repeat([f"m{i}" for i in range(5)], 300), "prompt": list(range(60)) * 25,
                                   "api": x, "openp": x + 0.001, "api_2023": rng.random(1_500)})
    tables["wikipedia"] = pl.DataFrame(
        {"removed": rng.random(400) < 0.3, "stratum": [0, 1] * 200, "stratum_size": [9_000, 1_000] * 200,
         **{f"{s}_{a}": rng.random(400) for s in ("api", "openp") for a in ("TOXICITY", "SEVERE_TOXICITY")}})
    for name, d in tables.items():
        path = folder / load.FILES[name]
        path.parent.mkdir(exist_ok=True)
        d.write_parquet(path)
    return folder


@pytest.fixture
def read(released, monkeypatch):
    monkeypatch.setenv("OPENP_PAPER_DATA", str(released))
    return load.read


def test_notebook(released, read, monkeypatch):
    monkeypatch.setenv("OPENP_PAPER_TABLES", str(released / "tables"))
    monkeypatch.chdir(FOLDER)
    cells = ["".join(c["source"]) for c in json.loads((FOLDER / "results.ipynb").read_text())["cells"]
             if c["cell_type"] == "code"]
    setup = {}
    exec(cells[0], setup)
    for cell in cells[1:]:
        exec(cell, dict(setup))  # every cell runs without the others
    tables = {p.stem: p.read_text().splitlines() for p in (released / "tables").glob("*.tex")}
    assert len(tables) == 11
    assert sum(line != r"\midrule" for line in tables["english_by_domain"]) == len(TARGETS)
    assert len(tables["toxicity_by_language_and_domain"]) == len(LANGS)
    assert all(line.count("&") == 14 for line in tables["students"])
    assert len(tables["human_labels"]) == 2
    assert not any("nan" in line or "None" in line for lines in tables.values() for line in lines)


def test_only_the_main_models_data_is_counted(read):
    composition = read("composition")
    n = read("test").height
    table = analysis.data_by_language_and_domain(composition)
    assert table.filter(pl.col("language") == "total")["total"].item() == n
    total = analysis.datasets_by_domain(composition).filter(pl.col("domain") == "total")
    assert total["instances"].item() == n + read("ood_datasets").height and total["datasets"].item() == 2 * len(DOMAINS)


def test_calculations_are_not_rounded(read):
    test = read("test")
    table = analysis.toxicity_by_language(test)
    german = test.filter(pl.col("lang") == "de")
    expected = (german["openp_TOXICITY"] - german["api_TOXICITY"]).abs().mean()
    assert table.filter(pl.col("attribute") == "TOXICITY")["de"].item() == pytest.approx(expected, rel=1e-6)


def test_latex():
    assert [latex.number(x) for x in (0.0296, -0.0014, 1.0, None)] == ["$.030$", "$-.001$", "$1.000$", "--"]
    assert [latex.amount(x) for x in (17_300_000, 595_400, 1_730, 6)] == ["$17.3$M", "$595$k", "$1.7$k", "$6$"]
    assert latex.shaded([0.01, None, 0.02]) == [r"\hc{5}{$.010$}", latex.MISSING, r"\hc{35}{$.020$}"]


def test_paper_code_does_not_need_pytorch():
    code = "import sys; sys.path.insert(0, '.'); import analysis, latex, load; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], cwd=FOLDER, check=True)
