"""Perspective-API-compatible HTTP server for OpenPerspective.

Serves the same request/response format as Perspective's `comments:analyze`, so client code written for
Perspective only needs a new URL:

    python -m openperspective.server --port 8080          # pip install -e ".[server]"

    curl -s -X POST "http://localhost:8080/v1alpha1/comments:analyze" -H "Content-Type: application/json" \
         -d '{"comment": {"text": "you are an idiot"}, "requestedAttributes": {"TOXICITY": {}, "INSULT": {}}}'

Request fields used: comment.text, requestedAttributes (names -> {} ; scoreType/scoreThreshold honoured), languages
(optional; omitted = detected by the model's language-ID head). Fields Perspective accepts but this server ignores:
doNotStore (nothing is ever stored), clientToken / sessionId (echoed back), spanAnnotations, context. The `key` query
parameter is accepted and ignored. Scores of the whole text are returned as summaryScore and as a single span
covering the text (Perspective's spanScores format); we do not compute sub-text span scores.

Also: POST /v1/score  {"texts": [...], "attributes": [...] | "all" | null}  -> batch scores (no language logic),
      GET /healthz.
The bridging and divisive attributes may be given with or without Perspective's "_EXPERIMENTAL" suffix.
"""
import argparse
import threading
from typing import Dict, List, Optional, Union

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

try:
    from .inference import DEFAULT_MODEL, OpenPerspective
except ImportError:  # next to inference.py in a checkpoint folder: python server.py
    from inference import DEFAULT_MODEL, OpenPerspective

MAX_TEXT_BYTES = 20480          # Perspective's documented comment-size limit (20 KB)
MAX_BATCH = 256

app = FastAPI(title="OpenPerspective API", version="1.0")
OP: Optional[OpenPerspective] = None
LOCK = threading.Lock()         # one model, one request at a time


def error(code: int, status: str, message: str, details: Optional[list] = None):
    """Google-API-style error body, as Perspective returns it."""
    body = {"error": {"code": code, "message": message, "status": status}}
    if details:
        body["error"]["details"] = details
    return JSONResponse(status_code=code, content=body)


def canonical(name: str) -> Optional[str]:
    """Map a requested attribute name to the model's head name (some carry the suffix _EXPERIMENTAL)."""
    if name in OP.targets:
        return name
    if name + "_EXPERIMENTAL" in OP.targets:
        return name + "_EXPERIMENTAL"
    return None


class Comment(BaseModel):
    text: str
    type: Optional[str] = "PLAIN_TEXT"


class AnalyzeRequest(BaseModel):
    comment: Comment
    requestedAttributes: Dict[str, dict]
    languages: Optional[List[str]] = None
    doNotStore: Optional[bool] = None
    clientToken: Optional[str] = None
    sessionId: Optional[str] = None
    spanAnnotations: Optional[bool] = None
    context: Optional[dict] = None


@app.post("/v1alpha1/comments:analyze")
def analyze(req: AnalyzeRequest, key: Optional[str] = None):
    text = req.comment.text
    if req.comment.type not in (None, "PLAIN_TEXT"):
        return error(400, "INVALID_ARGUMENT", "Only PLAIN_TEXT comments are supported.")
    if not text:
        return error(400, "INVALID_ARGUMENT", "Comment must be non-empty.")
    if len(text.encode("utf-8")) > MAX_TEXT_BYTES:
        return error(400, "INVALID_ARGUMENT", f"Comment text too long (max {MAX_TEXT_BYTES} bytes).")
    if not req.requestedAttributes:
        return error(400, "INVALID_ARGUMENT", "requestedAttributes must be non-empty.")
    names = {}
    for a in req.requestedAttributes:
        c = canonical(a)
        if c is None:
            return error(400, "INVALID_ARGUMENT", f"Unknown attribute: {a}. Available: "
                         + ", ".join(t.replace("_EXPERIMENTAL", "") for t in OP.targets))
        names[a] = c
    lang = None
    if req.languages:
        if len(req.languages) > 1:
            return error(400, "INVALID_ARGUMENT", "Only one request language is supported.")
        lang = req.languages[0]
    with LOCK:
        r = OP.analyze([text], attributes=list(names.values()), language=lang, strict=True)[0]
    if "error" in r:
        e = r["error"]
        detail = {"@type": "type.googleapis.com/google.commentanalyzer.v1alpha1.Error",
                  "errorType": e["errorType"],
                  "languageNotSupportedByAttributeError": e["languageNotSupportedByAttributeError"]}
        return error(400, "INVALID_ARGUMENT", e["message"], [detail])
    out = {}
    for asked, c in names.items():
        v = r["attributeScores"][c]["summaryScore"]["value"]
        opts = req.requestedAttributes[asked] or {}
        thr = opts.get("scoreThreshold")
        if thr is not None and v < float(thr):
            continue                      # Perspective omits attributes below the requested threshold
        score = {"value": v, "type": opts.get("scoreType") or "PROBABILITY"}
        out[asked] = {"spanScores": [{"begin": 0, "end": len(text), "score": score}], "summaryScore": score}
    resp = {"attributeScores": out, "languages": r["languages"], "detectedLanguages": r["detectedLanguages"]}
    if req.clientToken is not None:
        resp["clientToken"] = req.clientToken
    return resp


class ScoreRequest(BaseModel):
    texts: List[str]
    attributes: Union[None, str, List[str]] = None


@app.post("/v1/score")
def score(req: ScoreRequest):
    if not req.texts or len(req.texts) > MAX_BATCH:
        return error(400, "INVALID_ARGUMENT", f"texts must contain 1 to {MAX_BATCH} strings.")
    with LOCK:
        s = OP.score(req.texts)
    if req.attributes is None or req.attributes == "all":
        keep = list(OP.targets)
    else:
        want = [req.attributes] if isinstance(req.attributes, str) else req.attributes
        keep = [canonical(a) for a in want]
        if None in keep:
            return error(400, "INVALID_ARGUMENT", f"Unknown attribute in {want}.")
    return {"scores": [{a: x[a] for a in keep} for x in s]}


@app.get("/healthz")
def healthz():
    return {"status": "ok", "attributes": OP.targets, "languages": OP.langs}


@app.exception_handler(Exception)
async def internal(request: Request, exc: Exception):
    return error(500, "INTERNAL", "Internal error.")


def main():
    global OP
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--revision", default=None, help="pin a model revision (commit hash) for reproducibility")
    ap.add_argument("--device", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    kw = {"revision": a.revision} if a.revision else {}
    OP = OpenPerspective(a.model, device=a.device, **kw)
    import uvicorn
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
