"""Scores of a run or checkpoint, or of an open baseline, for the rows of a split.

    python -m openperspective.predict --run runs/research_lid --split data/v1/test --out pred/research.parquet
    python -m openperspective.predict --baseline detoxify --split data/v1/test --out pred/detoxify.parquet

Output: uid and one column per attribute (baselines: TOXICITY only). For a run, also detected_lang.
Baselines: Detoxify "multilingual" (pip install detoxify) and textdetox/xlmr-large-toxicity-classifier-v2.
"""
import argparse
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .data import Split
from .train import autocast, load_run, predict

TEXTDETOX = "textdetox/xlmr-large-toxicity-classifier-v2"


def baseline_scorer(name, device):
    if name == "detoxify":
        from detoxify import Detoxify

        model = Detoxify("multilingual", device=device)
        return lambda texts: model.predict(texts)["toxicity"]
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TEXTDETOX)
    model = AutoModelForSequenceClassification.from_pretrained(TEXTDETOX).to(device).eval()
    toxic = {v.lower(): int(k) for k, v in model.config.id2label.items()}.get("toxic", 1)

    def score(texts):
        enc = tokenizer(texts, truncation=True, max_length=256, padding=True, return_tensors="pt").to(device)
        with torch.no_grad(), autocast(torch.device(device)):
            return torch.softmax(model(**enc).logits.float(), -1)[:, toxic].cpu().numpy()

    return score


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--run", type=Path)
    what.add_argument("--baseline", choices=["detoxify", "textdetox"])
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    split = Split(a.split)
    out = {"uid": split.rows()["uid"]}
    if a.run:
        model, tokenizer = load_run(a.run)
        # as deployed: per-language heads are chosen by the detected language
        y, lid = predict(model.to(device), split, tokenizer, a.batch, a.workers, language="model")
        out.update({t: y[:, j] for j, t in enumerate(model.config.targets)})
        out["detected_lang"] = np.array(model.config.lid_classes)[lid.argmax(-1)]
    else:
        score = baseline_scorer(a.baseline, device)
        order = np.argsort(split.lengths(), kind="stable")
        y = np.zeros(len(split), dtype=np.float32)
        for i in range(0, len(order), a.batch):
            rows = order[i:i + a.batch]
            y[rows] = score([split.text_at(j) for j in rows])
        out["TOXICITY"] = y
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(out).write_parquet(a.out)


if __name__ == "__main__":
    main()
