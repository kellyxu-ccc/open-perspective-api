"""Prepare data -> train -> refit the language head -> export -> inference and server, on a tiny model."""
import json
import os
import socket
import subprocess
import sys

import numpy as np
import polars as pl
import pytest
import torch

from openperspective import train
from openperspective.attributes import ENGLISH_ONLY, TARGETS, TOXICITY
from openperspective.data import Split
from openperspective.prepare_data import build, read_scores, read_texts

STEPS = ["--batch", "64", "--epochs", "3", "--lr", "3e-3", "--workers", "0", "--log-every", "10", "--max-length", "32"]

RUDE = "this idiot is a idiot and you are a idiot for the town"


def module(name, *args):
    command = [sys.executable, "-m", f"openperspective.{name}", *map(str, args)]
    r = subprocess.run(command, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    return tmp_path_factory.mktemp("work")


@pytest.fixture(scope="module")
def data(work, corpus):
    texts, scores = corpus
    copy = texts[7].with_columns(uid=pl.lit("copy"), group=pl.lit("copy"))  # exact copy: one of the two is dropped
    texts.vstack(copy).write_parquet(work / "texts.parquet")
    with open(work / "scores.jsonl", "w") as f:
        for r in scores + [{**scores[7], "uid": "copy"}, {"uid": "t0", "ok": False, "err": "X"}]:
            f.write(json.dumps(r) + "\n")
    module("prepare_data", "--texts", work / "texts.parquet", "--scores", work / "scores.jsonl", "--out", work / "data",
           "--heldout", "d4", "--test-share", 0.1, "--val-share", 0.1, "--workers", 2)
    return work / "data"


@pytest.fixture(scope="module")
def run(work, data, backbone):
    train.main(["--data", str(data), "--out", str(work / "run"), "--backbone", backbone, *STEPS])
    return work / "run"


@pytest.fixture(scope="module")
def exported(work, data, run):
    module("fit_language_head", "--run", run, "--data", data, "--out", work / "run_lid", "--hidden", 0, 16,
           "--epochs", 60, "--fit-batch", 64, "--workers", 0)
    module("export", "--run", work / "run_lid", "--out", work / "exported")
    return work / "exported"


def test_splits(data, corpus):
    rows = {s: Split(data / s).rows() for s in ("train", "val", "test", "heldout_datasets")}
    assert set(rows["heldout_datasets"]["dataset"]) == {"d4"}
    uids = pl.concat(rows.values())["uid"]
    assert uids.n_unique() == len(uids) and not {"t7", "copy"} <= set(uids)
    group = dict(corpus[0].select("uid", "group").iter_rows()) | {"copy": "copy"}
    groups = {s: {group[u] for u in r["uid"]} for s, r in rows.items()}
    for a in groups:
        for b in groups:
            assert a == b or not groups[a] & groups[b]
    test = Split(data / "test")
    text = dict(corpus[0].select("uid", "text").iter_rows())
    for i, (uid, lang) in enumerate(rows["test"].select("uid", "lang").iter_rows()):
        assert test.text_at(i) == text.get(uid, text["t7"])
        assert np.isnan(test.y[i][TARGETS.index(ENGLISH_ONLY[0])]) == (lang == "de")


def test_labelled_texts_have_no_copy_in_train_or_val(work, data):
    texts, scores = read_texts([work / "texts.parquet"]), read_scores([work / "scores.jsonl"])
    share = {"test_share": 0.1, "val_share": 0.1}
    before, _ = build(texts, scores, **share)
    labelled = [before[s]["text"][0].upper() for s in ("train", "val", "test")]  # upper case: still a copy
    after, count = build(texts, scores, eval_texts=labelled, **share)
    assert count["val_copies_of_evaluation_texts"] == count["train_copies_of_evaluation_texts"] == 1
    seen = {t.upper() for s in ("train", "val") for t in after[s]["text"]}
    assert not seen & set(labelled[:2]) and after["test"].height == before["test"].height


def test_learns(run):
    log = [json.loads(line) for line in open(run / "log.jsonl")]
    val = [e for e in log if e["event"] == "val"]
    assert min(e["score"] for e in val) < 0.05 < val[0]["score"]
    assert not (run / "ckpt.pt").exists()


def test_language_head_refit_keeps_scores(work, exported, data):
    module("predict", "--run", work / "run", "--split", data / "test", "--out", work / "a.parquet", "--workers", 0)
    module("predict", "--run", work / "run_lid", "--split", data / "test", "--out", work / "b.parquet", "--workers", 0)
    a, b = pl.read_parquet(work / "a.parquet"), pl.read_parquet(work / "b.parquet")
    assert a.select(TARGETS).equals(b.select(TARGETS))
    assert (b["detected_lang"] == Split(data / "test").rows()["lang"]).mean() > 0.95
    module("evaluate", "--data", data, "--pred", work / "b.parquet", "--out", work / "report.json")
    module("evaluate", "--data", data, "--median", "--out", work / "median.json")
    model, median = (json.loads((work / f).read_text())["mae"]["all"] for f in ("report.json", "median.json"))
    assert model < 0.05 < median


def test_inference_and_server(exported):
    from fastapi.testclient import TestClient

    from openperspective import server
    from openperspective.inference import OpenPerspective

    op = OpenPerspective(str(exported), device="cpu")
    rude, kind = op.score([RUDE, "this is good news for the town"])
    assert set(rude) == set(TARGETS) and rude["TOXICITY"] > 0.7 > 0.3 > kind["TOXICITY"]
    assert list(op.analyze(["you are a kind person"])[0]["attributeScores"]) == TOXICITY
    german = "du bist ein guter Mensch und das ist gut"
    assert op.analyze([german])[0]["detectedLanguages"] == ["de"]
    assert "error" in op.analyze([german], attributes="all")[0]
    assert op.analyze([german], attributes="all", strict=False)[0]["unsupportedAttributes"] == ENGLISH_ONLY
    with pytest.raises(TypeError):
        op.score("a bare string")

    server.OP = op
    client = TestClient(server.app)
    url = "/v1alpha1/comments:analyze"
    ask = {"comment": {"text": RUDE}, "requestedAttributes": {"TOXICITY": {}, "NUANCE": {}}}
    r = client.post(url, json=ask, params={"key": "ignored"})
    assert r.status_code == 200 and set(r.json()["attributeScores"]) == {"TOXICITY", "NUANCE"}
    assert r.json()["attributeScores"]["TOXICITY"]["summaryScore"]["value"] == pytest.approx(rude["TOXICITY"], abs=1e-4)
    r = client.post(url, json={"comment": {"text": german}, "requestedAttributes": {"FLIRTATION": {}}})
    assert r.json()["error"]["details"][0]["errorType"] == "LANGUAGE_NOT_SUPPORTED_BY_ATTRIBUTE"
    assert client.post(url, json={**ask, "requestedAttributes": {"SPAM": {}}}).status_code == 400
    assert len(client.post("/v1/score", json={"texts": ["a", "b"]}).json()["scores"]) == 2


def test_exported_folder_works_on_its_own(exported):
    code = "from inference import OpenPerspective; print(OpenPerspective('.').score(['good news'])[0]['TOXICITY'])"
    r = subprocess.run([sys.executable, "-c", code], cwd=exported, capture_output=True, text=True)
    assert r.returncode == 0 and 0 < float(r.stdout) < 1, r.stderr[-2000:]


def test_resume_continues_the_same_run(work, data, backbone, monkeypatch):
    """Stopping after a checkpoint and resuming gives the weights of an uninterrupted run (dropout off)."""
    monkeypatch.setattr(torch.nn.Dropout, "forward", lambda self, x: x)
    args = ["--data", str(data), "--backbone", backbone, *STEPS, "--epochs", "1", "--checkpoint-minutes", "0"]
    train.main([*args, "--out", str(work / "whole")])

    replace, saves = os.replace, []

    def stop_after_20(src, dst):
        replace(src, dst)
        saves.append(str(dst).endswith("ckpt.pt"))
        if sum(saves) == 20:
            raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(train.os, "replace", stop_after_20)
        with pytest.raises(KeyboardInterrupt):
            train.main([*args, "--out", str(work / "whole2")])
    # the settings include the run folder, so the interrupted run resumes in place
    train.main([*args, "--out", str(work / "whole2"), "--resume"])
    a, b = (torch.load(work / r / "model.pt", weights_only=True) for r in ("whole", "whole2"))
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)


def test_two_processes_and_language_heads(work, data, backbone):
    """Distributed training (Gloo) of the per-language-heads variant."""
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    command = [sys.executable, "-m", "openperspective.train", "--data", str(data), "--out", str(work / "heads"),
               "--backbone", backbone, "--arch", "langheads", *STEPS, "--epochs", "1"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "WORLD_SIZE": "2",
           "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)}
    ranks = [subprocess.Popen(command, env={**env, "RANK": str(r), "LOCAL_RANK": str(r)}, stderr=subprocess.PIPE,
                              stdout=subprocess.DEVNULL, text=True) for r in range(2)]
    try:
        for p in ranks:
            assert p.wait(timeout=90) == 0, p.stderr.read()[-3000:]
    finally:
        for p in ranks:
            p.kill()
    module("predict", "--run", work / "heads", "--split", data / "test", "--out", work / "c.parquet", "--workers", 0)
    assert pl.read_parquet(work / "c.parquet").height == len(Split(data / "test"))
