import numpy as np
import polars as pl
import pytest

from openperspective.evaluate import evaluate, median_predictions
from openperspective.evaluate_human import evaluate as evaluate_human
from openperspective.metrics import auc, ranks, spearman


def test_ranks_and_auc_with_ties():
    assert ranks([10, 20, 20, 5]).tolist() == [2, 3.5, 3.5, 1]
    assert auc([1, 1, 0, 0], [0.9, 0.4, 0.4, 0.1]) == 0.875
    rng = np.random.default_rng(0)
    y, s = rng.random(200) < 0.3, rng.random(200).round(1)
    pairs = (s[y][:, None] > s[~y]) + 0.5 * (s[y][:, None] == s[~y])
    assert auc(y, s) == pytest.approx(pairs.mean())
    assert spearman([1, 2, 3], [2, 4, 9]) == pytest.approx(1)


def test_mae_pools_labelled_pairs():
    n = 60
    d = pl.DataFrame({
        "uid": [str(i) for i in range(2 * n)], "lang": ["en"] * n + ["de"] * n, "domain": ["A"] * n + ["Other"] * n,
        "dataset": ["x"] * 2 * n, "perturbation": [False] * 2 * n,
        "api_TOXICITY": [0.5] * 2 * n, "TOXICITY": [0.6] * n + [0.8] * n,
        "api_FLIRTATION": [0.2] * n + [None] * n, "FLIRTATION": [0.2] * 2 * n})
    r = evaluate(d, ["TOXICITY", "FLIRTATION"])
    assert r["mae"]["toxicity"] == pytest.approx(0.2)
    assert r["mae"]["all"] == pytest.approx((60 * 0.1 + 60 * 0.3) / 180)
    assert r["by_language"]["toxicity"]["worst"] == pytest.approx(0.3)
    assert list(r["by_domain"]["toxicity"]["values"]) == ["A"]
    assert r["mae_perturbed"]["all"] is None


def test_median_falls_back_to_language():
    train = pl.DataFrame({"lang": ["en"] * 3, "domain": ["A", "A", "B"], "api_TOXICITY": [0.1, 0.3, 0.9]})
    d = pl.DataFrame({"uid": ["1", "2"], "lang": ["en", "en"], "domain": ["A", "C"]})
    assert median_predictions(train, d, ["TOXICITY"])["TOXICITY"].to_list() == pytest.approx([0.2, 0.3])


def test_human_labels():
    rng = np.random.default_rng(1)
    y = rng.random(800) < 0.4
    good, bad = y + rng.normal(0, 0.5, 800), y + rng.normal(0, 2, 800)
    d = pl.DataFrame({"source": ["a", "b"] * 400, "positive": y, "m|TOXICITY": good, "w|TOXICITY": bad,
                      "attribute": ["INSULT", "TOXICITY"] * 400, "m|INSULT": good})
    r = evaluate_human(d, ["m", "w"], [("m", "w"), ("m", "m")], resamples=100)
    assert r["macro"]["m"]["auc"] > r["macro"]["w"]["auc"]
    assert r["pairs"]["m - w"]["ci"][0] > 0
    assert r["pairs"]["m - m"]["ci"] == [0, 0]
