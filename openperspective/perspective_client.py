"""Score texts with the Perspective API (the teacher).

    python -m openperspective.perspective_client texts.parquet --keys keys.txt --out scores/

The Perspective API is scheduled to shut down at the end of 2026; this is the client we collected our scores with.

Input: parquet with the columns uid, text and, optionally, lang. Output: <out>/<input name>.jsonl, one line per uid:
    {"uid", "ok": true, "scores": {attribute: score}, "detected": [...], "langs": [...], "attrs": [...], "t": unix time}
    {"uid", "ok": false, "err": type, "status": http status, "msg": ...}          (permanent failures only)
Uids that are already in the output are skipped, so the job can be stopped and restarted at any time.

keys.txt holds one "API_KEY QPS" per line (QPS defaults to 1). Quota is charged per request, not per attribute, so one
request asks for every attribute that the language supports. A request fails as a whole if one attribute does not
support the language; the client then drops that attribute for the language and remembers it.
"""
import argparse
import asyncio
import json
import re
import signal
import time
from collections import Counter
from pathlib import Path

import aiohttp
import pyarrow.parquet as pq

from .attributes import GROUPS, TARGETS, TOXICITY

API_URL = "https://commentanalyzer.googleapis.com/v1alpha1/comments:analyze"
MAX_BYTES = 20480
LANGUAGE_ERROR = re.compile(r"Attribute (\w+) does not support request languages?: ([\w\-, ]+)")


class TokenBucket:
    """Spaces requests evenly: the quota is averaged per minute, and bursts only produce 429 errors."""

    def __init__(self, qps):
        self.interval = 1.0 / qps
        self.next_t = time.monotonic()

    async def acquire(self):
        now = time.monotonic()
        wait = self.next_t - now
        self.next_t = max(now, self.next_t) + self.interval
        if wait > 0:
            await asyncio.sleep(wait)

    def penalize(self, seconds):
        self.next_t = max(self.next_t, time.monotonic() + seconds)


class Key:
    def __init__(self, key, qps=1.0):
        self.key, self.qps, self.bucket = key, qps, TokenBucket(qps)


def load_keys(path):
    lines = [line.split("#", 1)[0].split() for line in Path(path).expanduser().read_text().splitlines()]
    keys = [Key(p[0], float(p[1]) if len(p) > 1 else 1.0) for p in lines if p]
    if not keys:
        raise SystemExit(f"no keys in {path}")
    return keys


class AttributePolicy:
    """Which attributes to request for a language; learns from the API's language errors."""

    def __init__(self, attributes, state_path):
        self.attributes, self.state_path = list(attributes), Path(state_path)
        self.unsupported = {}
        if self.state_path.exists():
            self.unsupported = {k: set(v) for k, v in json.loads(self.state_path.read_text()).items()}

    def attrs(self, lang):
        return [a for a in self.attributes if a not in self.unsupported.get(lang or "default", ())]

    def learn(self, langs, attribute):
        for lang in langs:
            self.unsupported.setdefault(lang, set()).add(attribute)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({k: sorted(v) for k, v in self.unsupported.items()}, indent=1))
        tmp.replace(self.state_path)


class Scorer:
    def __init__(self, keys, policy, languages="auto", concurrency=8, max_retries=12, limit=0, skip_after=50,
                 api_url=API_URL):
        self.keys, self.policy, self.languages = keys, policy, languages
        self.concurrency, self.max_retries, self.limit = concurrency, max_retries, limit
        self.skip_after, self.api_url = skip_after, api_url
        # At least one of these must survive the attribute drops, or the language counts as unsupported.
        self.core = set(TOXICITY) & set(policy.attributes) or set(policy.attributes)
        self.stats, self.stop, self.taken = Counter(), False, 0
        # Until one request for a language succeeds, its requests run one at a time, so attribute drops are learned
        # once. After `skip_after` rejections without a success, the language is no longer sent.
        self.confirmed, self.probe_locks, self.rejections = set(), {}, Counter()

    async def analyze(self, session, text, lang):
        key = lang or "default"
        if key in self.confirmed:
            return await self._request(session, text, lang)
        async with self.probe_locks.setdefault(key, asyncio.Lock()):
            if key in self.confirmed:
                pass
            elif self.rejections[key] >= self.skip_after:
                return {"ok": False, "err": "UNSUPPORTED_LANGUAGE", "status": 0, "msg": f"not sent ({key})"}
            else:
                rec = await self._request(session, text, lang)
                if rec["ok"]:
                    self.confirmed.add(key)
                elif rec["err"] == "UNSUPPORTED_LANGUAGE":
                    self.rejections[key] += 1
                return rec
        return await self._request(session, text, lang)

    async def _request(self, session, text, lang):
        attrs = self.policy.attrs(lang)
        declared = self.languages == "hint" and lang not in (None, "und")
        backoff, transient = 2.0, 0
        while transient < self.max_retries:
            if not attrs:
                return {"ok": False, "err": "NO_SUPPORTED_ATTRIBUTES", "status": 400, "msg": str(lang)}
            key = min(self.keys, key=lambda k: k.bucket.next_t)
            await key.bucket.acquire()
            body = {"comment": {"text": text}, "requestedAttributes": {a: {} for a in attrs}, "doNotStore": True}
            if declared:
                body["languages"] = [lang]
            self.stats["requests"] += 1
            try:
                async with session.post(self.api_url, params={"key": key.key}, json=body,
                                        timeout=aiohttp.ClientTimeout(total=60)) as r:
                    status, data = r.status, await r.json(content_type=None)
            except (aiohttp.ClientError, asyncio.TimeoutError, json.JSONDecodeError):
                status, data = 0, {}
            if status == 200:
                scores = {a: v["summaryScore"]["value"] for a, v in data["attributeScores"].items()}
                rec = {"ok": True, "scores": scores, "detected": data.get("detectedLanguages"),
                       "langs": data.get("languages"), "attrs": attrs}
                if declared and self.languages == "auto":
                    rec["forced_lang"] = lang
                return rec
            if status in (0, 429) or status >= 500:
                self.stats[f"http_{status}"] += 1
                transient += 1
                if status:
                    key.bucket.penalize(min(backoff, 120))
                await asyncio.sleep(min(backoff, 120))
                backoff *= 2
                continue
            err = data.get("error", {}) if isinstance(data, dict) else {}
            msg = err.get("message", "")
            m = LANGUAGE_ERROR.search(msg)
            if not m:  # any other 4xx is a property of the text: record it
                kind = next((d["errorType"] for d in err.get("details", []) if d.get("errorType")), f"HTTP_{status}")
                return {"ok": False, "err": kind, "status": status, "msg": msg[:300]}
            langs = [s.strip() for s in m.group(2).split(",") if s.strip()]
            self.policy.learn(langs, m.group(1))
            drop = {m.group(1)}.union(*(self.policy.unsupported.get(x, set()) for x in langs))
            attrs = [a for a in attrs if a not in drop]
            if not self.core.intersection(attrs):
                if declared or lang in (None, "und"):
                    return {"ok": False, "err": "UNSUPPORTED_LANGUAGE", "status": status, "msg": msg[:300]}
                # Short texts are often detected as another language: retry once, declaring the given one.
                declared, attrs = True, self.policy.attrs(lang)
        return {"ok": False, "err": "MAX_RETRIES", "status": -1, "msg": ""}

    async def score_file(self, session, in_path, out_path):
        done = set()
        if out_path.exists():
            for line in open(out_path, encoding="utf-8"):
                try:
                    done.add(json.loads(line)["uid"])
                except (json.JSONDecodeError, KeyError):
                    pass  # last line cut off when the job was killed
            with open(out_path, "rb+") as f:  # start on a new line after a cut-off one
                f.seek(0, 2)
                if f.tell() and (f.seek(-1, 2), f.read(1))[1] != b"\n":
                    f.write(b"\n")
        table = pq.ParquetFile(in_path)
        columns = [c for c in ("uid", "text", "lang") if c in table.schema_arrow.names]
        print(f"{in_path}: {table.metadata.num_rows} rows, {len(done)} already scored", flush=True)
        queue = asyncio.Queue(maxsize=self.concurrency * 4)

        async def worker(out):
            while (item := await queue.get()) is not None:
                uid, text, lang = item
                if self.limit and self.taken >= self.limit:
                    self.stop = True
                if self.stop:
                    continue
                self.taken += 1
                if not text or not text.strip():
                    rec = {"ok": False, "err": "COMMENT_EMPTY", "status": 0, "msg": "not sent"}
                elif len(text.encode("utf-8")) > MAX_BYTES:
                    rec = {"ok": False, "err": "COMMENT_TOO_LONG", "status": 0, "msg": "not sent"}
                else:
                    rec = await self.analyze(session, text, lang)
                self.stats["ok" if rec["ok"] else rec["err"]] += 1
                if rec.get("err") != "MAX_RETRIES":  # those are tried again in the next run
                    out.write(json.dumps({"uid": uid, **rec, "t": int(time.time())}, ensure_ascii=False) + "\n")

        with open(out_path, "a", buffering=1, encoding="utf-8") as out:
            workers = [asyncio.create_task(worker(out)) for _ in range(self.concurrency)]
            for batch in table.iter_batches(batch_size=2048, columns=columns):
                d = batch.to_pydict()
                for item in zip(d["uid"], d["text"], d.get("lang") or [None] * len(d["uid"])):
                    if self.stop:
                        break
                    if item[0] not in done:
                        done.add(item[0])
                        await queue.put(item)
                if self.stop:
                    break
            for _ in workers:
                await queue.put(None)
            await asyncio.gather(*workers)

    async def run(self, files, out_dir):
        async def report():
            while True:
                await asyncio.sleep(60)
                print(dict(self.stats), flush=True)

        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=self.concurrency * 2)) as session:
            task = asyncio.create_task(report())
            for f in files:
                if not self.stop:
                    await self.score_file(session, f, out_dir / f"{f.stem}.jsonl")
            task.cancel()
        print("done", dict(self.stats), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--out", type=Path, default=Path("scores"))
    ap.add_argument("--groups", nargs="+", choices=list(GROUPS), help="attribute groups to request (default: all)")
    ap.add_argument("--languages", choices=["auto", "hint"], default="auto",
                    help="auto: the API detects the language; hint: declare the one in the lang column")
    ap.add_argument("--concurrency", type=int, default=0, help="requests in flight (default: 4 seconds' worth)")
    ap.add_argument("--max-retries", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="stop after this many texts")
    a = ap.parse_args()
    keys = load_keys(a.keys)
    a.out.mkdir(parents=True, exist_ok=True)
    attributes = [t for g in a.groups for t in GROUPS[g]] if a.groups else TARGETS
    concurrency = a.concurrency or min(256, max(4, int(4 * sum(k.qps for k in keys))))
    scorer = Scorer(keys, AttributePolicy(attributes, a.out / "_unsupported_attributes.json"), a.languages,
                    concurrency, a.max_retries, a.limit)

    def finish(*_):
        scorer.stop = True

    signal.signal(signal.SIGTERM, finish)
    signal.signal(signal.SIGINT, finish)
    asyncio.run(scorer.run(a.files, a.out))


if __name__ == "__main__":
    main()
