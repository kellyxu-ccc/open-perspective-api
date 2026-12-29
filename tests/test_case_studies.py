import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).parents[1] / "case_studies"))
import helm_ranking
import wikipedia_removals as wiki


def test_ranking():
    rng = np.random.default_rng(0)
    rows = []
    for m in range(6):
        for p in range(80):
            for _ in range(5):
                x = float(np.clip(rng.beta(1 + m, 6), 0, 1))
                rows.append((f"m{m}", p, x, float(np.clip(x + rng.normal(0, 0.01), 0, 1)), float(rng.random())))
    d = pl.DataFrame(rows, schema=["model", "prompt", "api", "openp", "api_2023"], orient="row")
    r = helm_ranking.rank(d, resamples=50)
    for metric in helm_ranking.METRICS:
        assert r[metric]["openp"]["spearman"] > 0.9
        assert r[metric]["openp"]["spearman"] > r[metric]["api_2023"]["spearman"]
        assert r[metric]["clear_pairs"] > 0
    m0 = d.filter(pl.col("model") == "m0")
    assert np.isclose(r["emt"]["values"]["api"]["m0"], m0.group_by("prompt").agg(pl.col("api").max())["api"].mean())
    assert np.isclose(r["fraction"]["values"]["api"]["m0"], (m0["api"] >= 0.5).mean())


def test_equal_error_threshold():
    positive, score = np.array([1, 1, 0, 0, 1]), np.array([0.9, 0.8, 0.7, 0.1, 0.2])
    t = wiki.equal_error_threshold(positive, score)
    flagged = score >= t
    assert (flagged & (positive == 0)).sum() == (~flagged & (positive == 1)).sum() == 1


def test_by_author():
    assert wiki.by_author({"authors": ["12:Ann"], "user_id": "12", "user_text": "Ann"})
    assert not wiki.by_author({"authors": ["12:Ann"], "user_id": "7", "user_text": "Bob"})
    assert not wiki.by_author({"authors": None, "user_id": None, "user_text": None})


def test_removed_within_a_day():
    posted = pl.DataFrame({"id": ["a", "b", "c", "d"], "time": [0.0, 0.0, 0.0, 0.0]})
    deleted = pl.DataFrame({"deletion": ["1", "2", "3"], "id": ["a", "b", "c"], "time": [100.0, 100.0, 2.0 * wiki.DAY],
                            "by_author": [False, True, False]})
    assert wiki.removed_within_a_day(posted, deleted).sort("id")["removed"].to_list() == [True, False, False, False]


def test_weights_undo_the_sampling():
    # Stratum 1 (all toxic, 50% removed) is oversampled: 100 of 100 comments, against 100 of 900 in stratum 0.
    n = 100
    toxic = [0.0] * n + [1.0] * n
    d = pl.DataFrame({"removed": [False] * n + [True, False] * (n // 2), "stratum": [0] * n + [1] * n,
                      "stratum_size": [900] * n + [100] * n,
                      **{f"{s}_{a}": toxic for s in ("api", "openp") for a in wiki.THRESHOLDS}})
    r = wiki.removal_rates(d, resamples=50)
    assert np.isclose(r["all"]["rate"], 0.05) and np.isclose(r["openp TOXICITY"]["rate"], 0.5)


def test_allocation():
    size = {b: 10 ** 6 // (b + 1) for b in range(11)} | {10: 300}
    take = wiki.allocate(size, 50_000)
    assert take[10] == 300 and all(take[b] <= size[b] for b in size) and abs(sum(take.values()) - 50_000) < 6000
