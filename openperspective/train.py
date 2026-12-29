"""Train the model on Perspective API scores.

    torchrun --standalone --nproc_per_node 4 -m openperspective.train --data data/v1 --out runs/research

The defaults are the settings of the released model. Loss: binary cross-entropy against the API's soft scores, clipped
to [0.005, 0.995]; missing scores are masked; each attribute is averaged over its own labelled rows, and the attributes
are weighted equally. The language head is trained at the same time on detached features. Validation runs every quarter
epoch, the checkpoint with the lowest mean validation MAE over the attributes is kept, and training stops after three
evaluations without improvement.

--batch is the global batch. All ranks draw the same permutation and take their part of each global batch. The run
folder holds config.json, log.jsonl, model.pt (the selected weights) and, while training, ckpt.pt: if the job is
killed, add --resume to the same command to continue.
"""
import argparse
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from .attributes import LANGS, LID_CLASSES, attribute_languages
from .configuration_open_perspective import OpenPerspectiveConfig
from .data import Collate, Split, loader, read_targets
from .modeling_open_perspective import OpenPerspectiveModel


def build_model(backbone, targets, arch="v1", max_length=256):
    """The model with pretrained encoder weights and new heads."""
    encoder_config = AutoConfig.from_pretrained(backbone)
    config = OpenPerspectiveConfig(
        backbone=encoder_config.to_dict(), arch=arch, targets=list(targets), langs=LANGS, lid_classes=LID_CLASSES,
        max_length=max_length, attribute_languages=attribute_languages(targets))
    model = OpenPerspectiveModel(config)
    model.enc = AutoModel.from_pretrained(backbone, attn_implementation="sdpa", dtype=torch.float32)
    if getattr(model.enc, "pooler", None) is not None:
        model.enc.pooler = None  # unused parameters break DDP
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and not name.startswith("enc."):
            module.reset_parameters()
    return model


def load_run(run, name="model.pt"):
    """The model of a run folder."""
    run = Path(run)
    c = json.loads((run / "config.json").read_text())
    model = OpenPerspectiveModel(OpenPerspectiveConfig(**c["model"]))
    model.load_state_dict(torch.load(run / name, map_location="cpu", weights_only=True))
    return model, AutoTokenizer.from_pretrained(c["backbone"])


def masked_bce(logits, y, mask):
    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none") * mask
    n = mask.sum(0)
    has = n > 0
    return (loss.sum(0)[has] / n[has]).mean()


def autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


@torch.no_grad()
def predict(model, split, tokenizer, batch=512, workers=0, language="data", index=None):
    """Scores (rows x attributes) and language probabilities, in row order.
    language, for a model with per-language heads: "data" uses the language in the data, "model" the detected one."""
    device = next(model.parameters()).device
    index = np.arange(len(split)) if index is None else np.asarray(index)
    order = index[np.argsort(split.lengths()[index], kind="stable")]
    was_training = model.training
    model.eval()
    y = np.zeros((len(split), len(model.config.targets)), dtype=np.float32)
    lid = np.zeros((len(split), len(model.config.lid_classes)), dtype=np.float32)
    for b in loader(split, tokenizer, order, batch, model.config.max_length, workers):
        with autocast(device):
            o = model(b["input_ids"].to(device), b["attention_mask"].to(device),
                      language_ids=b["lang"].to(device) if language == "data" else None)
        i = b["idx"].numpy()
        y[i] = torch.sigmoid(o.logits).cpu().numpy()
        lid[i] = torch.softmax(o.language_logits, -1).cpu().numpy()
    model.train(was_training)
    return y[index], lid[index]


def attribute_mae(pred, y, targets):
    err = np.abs(pred - y)
    return {t: float(np.nanmean(err[:, j])) for j, t in enumerate(targets) if not np.isnan(err[:, j]).all()}


def rank_order(perm, batch, world, rank):
    """Rows of this rank, in order. The permutation is wrapped round to a whole number of global batches."""
    if world == 1:
        return perm
    perm = np.concatenate([perm, np.resize(perm, -len(perm) % batch)])
    return perm.reshape(-1, world, batch // world)[:, rank].reshape(-1)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="output of openperspective.prepare_data")
    ap.add_argument("--out", type=Path, required=True, help="run folder")
    ap.add_argument("--train-index", type=Path, help=".npy with the train rows to use, e.g. a licence subset")
    ap.add_argument("--val-index", type=Path, help=".npy with the val rows to use")
    ap.add_argument("--backbone", default="jhu-clsp/mmBERT-small")
    ap.add_argument("--arch", choices=["v1", "langheads"], default="v1",
                    help="langheads: one attribute layer per language")
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--language-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.05, help="share of all steps")
    ap.add_argument("--evals-per-epoch", type=int, default=4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--eval-batch", type=int, default=512)
    ap.add_argument("--workers", type=int, default=8, help="data-loader workers per GPU")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--checkpoint-minutes", type=float, default=5)
    ap.add_argument("--seed", type=int, default=20261026)
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    world, rank, local = (int(os.environ.get(k, d)) for k, d in (("WORLD_SIZE", 1), ("RANK", 0), ("LOCAL_RANK", 0)))
    cuda = torch.cuda.is_available()
    device = torch.device("cuda", local) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(local)
    if world > 1:
        torch.distributed.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(minutes=90))
    assert a.batch % world == 0, "--batch must be a multiple of the number of processes"
    main_rank = rank == 0

    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k not in ("resume", "workers")}
    state = None
    if a.resume and (a.out / "ckpt.pt").exists():
        state = torch.load(a.out / "ckpt.pt", map_location="cpu", weights_only=True, mmap=True)
        assert state["settings"] == settings, "--resume needs the same arguments"
    elif a.out.exists() and main_rank:
        raise SystemExit(f"{a.out} already exists" + (" but has no ckpt.pt" if a.resume else ""))
    if world > 1:
        torch.distributed.barrier()
    if main_rank:
        a.out.mkdir(parents=True, exist_ok=True)

    def log(**kw):
        if main_rank:
            line = json.dumps({**kw, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            print(line, flush=True)
            with open(a.out / "log.jsonl", "a") as f:
                f.write(line + "\n")

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)  # the same on every rank
    targets = read_targets(a.data)
    train = Split(a.data / "train")
    index = np.load(a.train_index) if a.train_index else np.arange(len(train))
    tokenizer = AutoTokenizer.from_pretrained(a.backbone)
    model = build_model(a.backbone, targets, a.arch, a.max_length).to(device)
    if main_rank:
        val = Split(a.data / "val")
        val_index = np.load(a.val_index) if a.val_index else np.arange(len(val))

    groups, clipped = {}, []
    for name, p in model.named_parameters():
        language = name.startswith("lid_out.")
        decay = 0.0 if p.ndim < 2 or "norm" in name.lower() else a.weight_decay
        groups.setdefault((a.language_lr if language else a.lr, decay), []).append(p)
        if not language:
            clipped.append(p)
    optimizer = torch.optim.AdamW([{"params": ps, "lr": lr, "weight_decay": wd} for (lr, wd), ps in groups.items()],
                                  fused=cuda)
    steps_per_epoch = math.ceil(len(index) / a.batch)
    total = steps_per_epoch * a.epochs
    schedule = get_linear_schedule_with_warmup(optimizer, int(a.warmup * total), total)
    eval_at = {round(steps_per_epoch * k / a.evals_per_epoch) for k in range(1, a.evals_per_epoch * a.epochs + 1)}

    step, best, since_best = 0, None, 0
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        step, best, since_best = state["step"], state["best"], state["since_best"]
        del state
        log(event="resume", step=step)
    elif main_rank:
        config = {**settings, "model": model.config.to_dict(), "train_rows": len(index), "val_rows": len(val_index),
                  "steps_per_epoch": steps_per_epoch, "world_size": world,
                  "parameters": sum(p.numel() for p in model.parameters())}
        (a.out / "config.json").write_text(json.dumps(config, indent=1))
        log(event="start", **{k: config[k] for k in ("train_rows", "val_rows", "steps_per_epoch", "parameters")})

    ddp = model
    if world > 1:
        ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local] if cuda else None,
                                                        gradient_as_bucket_view=True)

    def save_checkpoint():
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                    "step": step, "best": best, "since_best": since_best, "settings": settings}, a.out / "ckpt.tmp")
        os.replace(a.out / "ckpt.tmp", a.out / "ckpt.pt")

    def evaluate():
        nonlocal best, since_best
        pred, lid = predict(model, val, tokenizer, a.eval_batch, a.workers, index=val_index)
        mae = attribute_mae(pred, np.asarray(val.y[val_index]), targets)
        score = float(np.mean(list(mae.values())))
        agree = float((lid.argmax(-1) == np.asarray(val.lid[val_index])).mean())
        since_best = 0 if best is None or score < best else since_best + 1
        if since_best == 0:
            best = score
            torch.save(model.state_dict(), a.out / "model.tmp")
            os.replace(a.out / "model.tmp", a.out / "model.pt")
        log(event="val", step=step, epoch=round(step / steps_per_epoch, 3), score=score, best=best,
            language_agreement=agree, mae=mae)
        return since_best >= a.patience

    model.train()
    collate = Collate(train, tokenizer, a.max_length)
    stop, losses, last_save, seen, t0 = False, [], time.time(), 0, time.time()
    for epoch in range(a.epochs):
        order = rank_order(index[rng.permutation(len(index))], a.batch, world, rank)
        done = max(0, step - epoch * steps_per_epoch)  # batches of this epoch that were trained before a restart
        if stop or done >= steps_per_epoch:
            continue
        per_rank = a.batch // world
        batches = torch.utils.data.DataLoader(train, sampler=order[done * per_rank:].tolist(), batch_size=per_rank,
                                              num_workers=a.workers, collate_fn=collate, pin_memory=cuda)
        for b in batches:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with autocast(device):
                o = ddp(b["input_ids"], b["attention_mask"], language_ids=b["lang"])
            loss = masked_bce(o.logits, b["y"], b["mask"].float())
            language_loss = F.cross_entropy(o.language_logits, b["lid"])  # reaches the language head only
            optimizer.zero_grad(set_to_none=True)
            (loss + language_loss).backward()
            norm = torch.nn.utils.clip_grad_norm_(clipped, 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            seen += a.batch
            losses.append(loss.detach())
            if step % a.log_every == 0:
                log(event="train", step=step, epoch=round(step / steps_per_epoch, 3), grad_norm=float(norm),
                    loss=float(torch.stack(losses).mean()), lr=schedule.get_last_lr()[0],
                    rows_per_second=round(seen / (time.time() - t0)))
                losses = []
            if step in eval_at:
                flag = torch.tensor([float(evaluate()) if main_rank else 0.0], device=device)
                if world > 1:
                    torch.distributed.broadcast(flag, 0)
                if flag.item():
                    stop = True
                    break
            if main_rank and time.time() - last_save > 60 * a.checkpoint_minutes:
                save_checkpoint()
                last_save = time.time()
    log(event="done", step=step, stopped_early=stop, best=best)
    if main_rank:
        (a.out / "ckpt.pt").unlink(missing_ok=True)
    if world > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
