"""Refit the language head of a trained run on the mean-pooled output of the frozen encoder.

    python -m openperspective.fit_language_head --run runs/research --data data/v1 --out runs/research_lid

During training the language head reads the shared 512-d layer, which keeps only what the attributes need. The
mean-pooled encoder output holds more language information. The head is detached, so the attribute scores do not change.
Heads of several sizes are fitted (--hidden; 0 is a linear head). The size and epoch with the best validation agreement,
averaged over the classes, are kept.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .attributes import LID_CLASSES
from .data import Split, loader
from .modeling_open_perspective import language_head
from .train import autocast, load_run


@torch.no_grad()
def features(model, split, tokenizer, index, batch, workers):
    device = next(model.parameters()).device
    order = np.argsort(split.lengths()[index], kind="stable")
    out = torch.empty((len(index), model.config.backbone["hidden_size"]), device=device)
    position = 0
    for b in loader(split, tokenizer, index[order], batch, model.config.max_length, workers):
        with autocast(device):
            pooled = model(b["input_ids"].to(device), b["attention_mask"].to(device), b["lang"].to(device)).pooled
        out[torch.from_numpy(order[position:position + len(pooled)]).to(device)] = pooled.float()
        position += len(pooled)
    labels = torch.from_numpy(np.asarray(split.lid[index], dtype=np.int64)).to(device)
    return out, labels


@torch.no_grad()
def agreement(head, x, y):
    """Share of rows where the head agrees with the label: overall, and averaged over the classes in the data."""
    ok = torch.cat([head(x[i:i + 65536]).argmax(-1) for i in range(0, len(x), 65536)]) == y
    by_class = {LID_CLASSES[k]: float(ok[y == k].float().mean()) for k in y.unique().tolist()}
    return float(ok.float().mean()), float(np.mean(list(by_class.values()))), by_class


def fit(x, y, x_val, y_val, hidden, epochs, batch, seed):
    """The best (macro agreement, hidden units, epoch, weights, overall agreement) over sizes and epochs."""
    best = None
    steps = epochs * -(-len(x) // batch)
    for units in hidden:
        torch.manual_seed(seed)
        head = language_head(x.shape[1], units, len(LID_CLASSES)).to(x.device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1 - s / steps)
        for epoch in range(1, epochs + 1):
            for rows in torch.randperm(len(x), device=x.device).split(batch):
                loss = F.cross_entropy(head(x[rows]), y[rows])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                schedule.step()
            overall, macro, _ = agreement(head, x_val, y_val)
            print(json.dumps({"hidden": units, "epoch": epoch, "agreement": overall, "macro": macro}), flush=True)
            if best is None or macro > best[0]:
                weights = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
                best = (macro, units, epoch, weights, overall)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train-rows", type=int, default=6_000_000)
    ap.add_argument("--val-rows", type=int, default=200_000)
    ap.add_argument("--hidden", type=int, nargs="+", default=[1024, 2048], help="hidden units to try; 0 = linear")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--fit-batch", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=512, help="for running the encoder")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261105)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} already exists")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = json.loads((a.run / "config.json").read_text())
    model, tokenizer = load_run(a.run)
    model = model.to(device).eval()
    rng = np.random.default_rng(a.seed)
    data = []
    for name, rows in (("train", a.train_rows), ("val", a.val_rows)):
        split = Split(a.data / name)
        subset = config.get(f"{name}_index")  # only rows that this run was trained / validated on
        pool = np.load(subset) if subset else np.arange(len(split))
        index = np.sort(rng.choice(pool, min(rows, len(pool)), replace=False))
        data += features(model, split, tokenizer, index, a.batch, a.workers)
    macro, units, epoch, weights, overall = fit(*data, a.hidden, a.epochs, a.fit_batch, a.seed)

    state = {k: v for k, v in torch.load(a.run / "model.pt", map_location="cpu", weights_only=True).items()
             if not k.startswith("lid_out.")}
    state.update({f"lid_out.{k}": v for k, v in weights.items()})
    config["model"].update(lid_input="pooled", lid_hidden=units)
    config["language_head"] = {"run": str(a.run), "hidden": units, "epoch": epoch, "val_agreement": overall,
                               "val_agreement_macro": macro}
    a.out.mkdir(parents=True)
    torch.save(state, a.out / "model.pt")
    (a.out / "config.json").write_text(json.dumps(config, indent=1))
    print(json.dumps(config["language_head"]))


if __name__ == "__main__":
    main()
