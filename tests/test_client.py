import asyncio
import json

import polars as pl
from aiohttp import web

from openperspective.attributes import ENGLISH_ONLY, TARGETS, TOXICITY
from openperspective.perspective_client import AttributePolicy, Key, Scorer


def fake_api(calls):
    """English supports everything, German the toxicity attributes, other languages nothing."""

    async def analyze(request):
        body = await request.json()
        calls.append(body)
        text, asked = body["comment"]["text"], list(body["requestedAttributes"])
        if text == "busy" and sum(c["comment"]["text"] == "busy" for c in calls) == 1:
            return web.json_response({"error": {"message": "quota"}}, status=429)
        lang = body.get("languages", [{"d": "de", "x": "xx"}.get(text[0], "en")])[0]
        ok = {"en": TARGETS, "de": TOXICITY}.get(lang, [])
        bad = [a for a in asked if a not in ok]
        if bad:
            msg = f"Attribute {bad[0]} does not support request languages: {lang}"
            return web.json_response({"error": {"message": msg, "details": [{"errorType": "L"}]}}, status=400)
        scores = {a: {"summaryScore": {"value": 0.5}} for a in asked}
        return web.json_response({"attributeScores": scores, "languages": [lang], "detectedLanguages": [lang]})

    app = web.Application()
    app.router.add_post("/", analyze)
    return app


def run(tmp_path, texts, langs, limit=0):
    calls = []
    f = tmp_path / "in.parquet"
    pl.DataFrame({"uid": [str(i) for i in range(len(texts))], "text": texts, "lang": langs}).write_parquet(f)

    async def go():
        runner = web.AppRunner(fake_api(calls))
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        policy = AttributePolicy(TARGETS, tmp_path / "state.json")
        scorer = Scorer([Key("k", 1000)], policy, concurrency=4, limit=limit, api_url=f"http://127.0.0.1:{port}/")
        await scorer.run([f], tmp_path)
        await runner.cleanup()

    asyncio.run(go())
    return calls, {r["uid"]: r for r in map(json.loads, open(tmp_path / "in.jsonl"))}


def test_scores_languages_and_resume(tmp_path):
    texts = ["hello", "du da", "", "xyz", "busy", "du dort"]
    langs = ["en", "de", "en", "de", "en", "de"]
    calls, out = run(tmp_path, texts, langs)
    assert set(out["0"]["scores"]) == set(TARGETS)
    assert set(out["1"]["scores"]) == set(out["5"]["scores"]) == set(TOXICITY)
    assert out["2"]["err"] == "COMMENT_EMPTY"
    assert out["3"]["ok"] and out["3"]["forced_lang"] == "de"  # detected as unsupported, then declared
    assert out["4"]["ok"]  # after a 429
    assert set(json.loads((tmp_path / "state.json").read_text())["de"]) == set(ENGLISH_ONLY)
    assert all(c["doNotStore"] for c in calls)
    calls, again = run(tmp_path, texts, langs)
    assert not calls and len(again) == 6


def test_limit(tmp_path):
    calls, out = run(tmp_path, ["hello"] * 20, ["en"] * 20, limit=5)
    assert len(out) == len(calls) == 5


