"""Perspective-API-style inference.

    from openperspective.inference import OpenPerspective
    op = OpenPerspective()                                # the released model, or a repository name / local folder
    op.score(["you are an idiot", "thanks for the help"])
    # -> [{"TOXICITY": 0.93, "SEVERE_TOXICITY": ..., ...}, ...]
    op.analyze(["du bist ein idiot"])
    # -> [{"attributeScores": {"TOXICITY": {"summaryScore": {"value": 0.91, "type": "PROBABILITY"}}, ...},
    #      "languages": ["de"], "detectedLanguages": ["de"], "languageProbabilities": {"de": 0.98, ...}}]

score(texts): the scores of all attributes for every text, whatever its language.
analyze(texts, attributes=None, language=None, strict=True): one Perspective-style response per text.
  attributes: None = the 6 toxicity attributes, which support all 18 languages; "all" = every attribute (the others are
      English-only); or a list of names.
  language: if given, it is used to check attribute support. If None, the model detects it.
  strict=True: a text whose detected language is unsupported (p(other) >= 0.8), or an attribute that does not support
      the language, gives the API's LANGUAGE_NOT_SUPPORTED_BY_ATTRIBUTE error.
  strict=False: all requested attributes are returned; those that do not support the language are also listed under
      "unsupportedAttributes".

The model reads the first 256 tokens of a text. This file has no dependency on the rest of the package, so it is also
shipped with every exported checkpoint.
"""
import json
from typing import Dict, List, Optional, Union

import torch
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL = "open-perspective/open-perspective-api-mmbert-small"
OTHER_THRESHOLD = 0.8
PRODUCTION_ATTRIBUTES = ["TOXICITY", "SEVERE_TOXICITY", "IDENTITY_ATTACK", "INSULT", "PROFANITY", "THREAT"]


def _check_texts(texts):
    """texts as a list of str, else TypeError with an explanation."""
    if texts is None:
        raise TypeError("texts is None; pass a list of strings, e.g. op.score([\"some text\"])")
    if isinstance(texts, (str, bytes)):
        raise TypeError(f"texts must be a list of strings, not a single {type(texts).__name__}; wrap it in a list: "
                        f"op.score([text])")
    try:
        texts = list(texts)
    except TypeError:
        raise TypeError(f"texts must be a list of strings; got {type(texts).__name__}") from None
    for i, t in enumerate(texts):
        if not isinstance(t, str):
            raise TypeError(f"texts[{i}] is {type(t).__name__} ({t!r:.40}), not str; every text must be a string "
                            f"(convert or drop missing values, e.g. NaN/None, before scoring)")
    return texts


class OpenPerspective:
    def __init__(self, path=DEFAULT_MODEL, device=None, dtype=torch.bfloat16, batch_size=64,
                 other_threshold=OTHER_THRESHOLD, **hub_kwargs):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, **hub_kwargs)
        self.model = AutoModel.from_pretrained(path, trust_remote_code=True, **hub_kwargs).to(self.device).eval()
        self.dtype = dtype if self.device != "cpu" else torch.float32
        self.batch_size = batch_size
        self.other_threshold = other_threshold
        c = self.model.config
        self.targets, self.langs, self.lid_classes = c.targets, c.langs, c.lid_classes
        self.support = c.attribute_languages
        self.langheads = c.arch == "langheads"

    @torch.no_grad()
    def _run(self, texts, language_ids=None):
        """Per text: the scores of all attributes and the language probabilities (None without a language head)."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out_s, out_p = [None] * len(texts), [None] * len(texts)
        for b in range(0, len(texts), self.batch_size):
            idx = order[b:b + self.batch_size]
            enc = self.tok([texts[i] for i in idx], truncation=True, max_length=self.model.config.max_length,
                           padding=True, return_tensors="pt").to(self.device)
            lid = None if language_ids is None else torch.tensor([language_ids[i] for i in idx], device=self.device)
            with torch.autocast(self.device if self.device != "cpu" else "cpu", dtype=self.dtype,
                                enabled=self.device != "cpu"):
                o = self.model(enc.input_ids, enc.attention_mask, language_ids=lid)
            s = torch.sigmoid(o.logits.float()).cpu().tolist()
            p = (torch.softmax(o.language_logits.float(), -1).cpu().tolist() if o.language_logits is not None
                 else [None] * len(idx))
            for k, i in enumerate(idx):
                out_s[i] = dict(zip(self.targets, s[k]))
                out_p[i] = None if p[k] is None else dict(zip(self.lid_classes, p[k]))
        return out_s, out_p

    def score(self, texts: List[str]) -> List[Dict[str, float]]:
        return self._run(_check_texts(texts))[0]

    def analyze(self, texts: List[str], attributes: Union[None, str, List[str]] = None, language: Optional[str] = None,
                strict: bool = True) -> List[dict]:
        texts = _check_texts(texts)
        if attributes is None:
            attributes = list(PRODUCTION_ATTRIBUTES)
        elif isinstance(attributes, str):
            attributes = list(self.targets) if attributes.lower() == "all" else [attributes]
        else:
            attributes = list(attributes)
        if not attributes:
            raise ValueError("attributes is empty; use None (6 production attributes), \"all\" or a list of names")
        bad = [a for a in attributes if a not in self.targets]
        if bad:
            raise ValueError(f"unknown attributes {bad}; available: {self.targets}")
        if language is not None and language not in self.langs:
            if strict:
                return [self._lang_error(language, attributes) for _ in texts]
            language = None   # strict=False: treat as no language given
        lang_ids = [self.langs.index(language)] * len(texts) if (language is not None and self.langheads) else None
        scores, probs = self._run(texts, lang_ids)
        res = []
        for s, p in zip(scores, probs):
            r = {}
            if language is not None:
                lang, detected = language, []
            elif p is not None:
                best = max(self.langs, key=lambda name: p[name])   # most probable supported language
                if strict and p["other"] >= self.other_threshold:
                    e = self._lang_error("other", attributes)
                    e["languageProbabilities"] = p
                    res.append(e)
                    continue
                lang, detected = best, [best]
                r["languageProbabilities"] = p
            else:
                lang, detected = None, []
            check = lang if lang is not None else "en"
            unsup = [a for a in attributes if check not in self.support.get(a, self.langs)]
            if unsup and strict:
                e = self._lang_error(check, unsup, detected)
                if "languageProbabilities" in r:
                    e["languageProbabilities"] = r["languageProbabilities"]
                res.append(e)
                continue
            r = {"attributeScores": {a: {"summaryScore": {"value": s[a], "type": "PROBABILITY"}} for a in attributes},
                 "languages": [lang] if lang else [], "detectedLanguages": detected, **r}
            if unsup:
                r["unsupportedAttributes"] = unsup
            res.append(r)
        return res

    @staticmethod
    def _lang_error(lang, attributes, detected=None):
        return {"error": {"code": 400, "status": "INVALID_ARGUMENT", "errorType": "LANGUAGE_NOT_SUPPORTED_BY_ATTRIBUTE",
                          "message": f"Attribute {attributes[0]} does not support request languages: "
                                     f"{'unsupported' if lang == 'other' else lang}",
                          "languageNotSupportedByAttributeError": {"detectedLanguages": list(detected or []),
                                                                    "attribute": attributes[0]}}}


def score(texts, model=DEFAULT_MODEL, **kw):
    return OpenPerspective(model, **kw).score(texts)


def analyze(texts, attributes=None, language=None, strict=True, model=DEFAULT_MODEL, **kw):
    return OpenPerspective(model, **kw).analyze(texts, attributes, language, strict)


if __name__ == "__main__":
    import sys
    print(json.dumps(analyze(sys.argv[1:] or ["you are a wonderful person", "you are an idiot"]), indent=1))
