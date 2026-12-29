"""Exact and near duplicates."""
import hashlib
import re
import unicodedata

import numpy as np

SHINGLE, MAX_CHARS = 5, 4000  # character 5-grams of the first 4,000 characters
PERMUTATIONS, BANDS, ROWS = 128, 16, 8
THRESHOLD = 0.9

_rng = np.random.default_rng(20261119)
_A = _rng.integers(1, 2**63, PERMUTATIONS, dtype=np.uint64) | np.uint64(1)
_B = _rng.integers(0, 2**63, PERMUTATIONS, dtype=np.uint64)
_POW = np.array([pow(1099511628211, k, 2**64) for k in range(SHINGLE)], dtype=np.uint64)
_MIX = np.array([pow(0x9E3779B97F4A7C15, k, 2**64) for k in range(ROWS)], dtype=np.uint64)
_ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u180e]")
_SPACE = re.compile(r"\s+")


def _blake(text):
    return hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=16).hexdigest()


def exact_key(text):
    """Key for removing duplicates inside the data: Unicode NFC, no zero-width characters, single spaces. Case and
    width variants stay distinct, because the Perspective API scores them differently."""
    return _blake(_SPACE.sub(" ", _ZERO_WIDTH.sub("", unicodedata.normalize("NFC", text))).strip())


def normalize(text):
    """Stronger normalization, for comparing training with evaluation texts: NFKC, lower case, single spaces."""
    return _SPACE.sub(" ", _ZERO_WIDTH.sub("", unicodedata.normalize("NFKC", text)).lower()).strip()


def signature(text):
    """MinHash signature of a normalized text."""
    codes = np.frombuffer(text[:MAX_CHARS].encode("utf-32-le", "surrogatepass"), dtype=np.uint32).astype(np.uint64)
    n = max(1, len(codes) - SHINGLE + 1)
    grams = np.zeros(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(min(SHINGLE, len(codes))):
            grams += codes[k:k + n] * _POW[k]
        hashes = (_A[:, None] * np.unique(grams)[None, :] + _B[:, None]) >> np.uint64(32)
    return hashes.min(axis=1).astype(np.uint32)


def _bands(signatures):
    s = signatures.astype(np.uint64).reshape(len(signatures), BANDS, ROWS)
    with np.errstate(over="ignore"):
        return (s * _MIX).sum(axis=2) + np.arange(BANDS, dtype=np.uint64)


class DuplicateIndex:
    """Finds exact (normalized) and near copies (estimated Jaccard similarity >= 0.9) of reference texts."""

    def __init__(self, texts, max_candidates=64):
        texts = [normalize(t) for t in texts]
        self.max_candidates = max_candidates
        self.exact = {_blake(t) for t in texts}
        self.sig = np.stack([signature(t) for t in texts]) if texts else np.zeros((0, PERMUTATIONS), np.uint32)
        keys = _bands(self.sig)
        self.order = np.argsort(keys, axis=0, kind="stable")
        self.keys = np.take_along_axis(keys, self.order, axis=0)

    def contains(self, text):
        text = normalize(text)
        if _blake(text) in self.exact:
            return True
        if not len(self.sig):
            return False
        sig = signature(text)
        for b, key in enumerate(_bands(sig[None])[0]):
            lo = np.searchsorted(self.keys[:, b], key, side="left")
            hi = min(np.searchsorted(self.keys[:, b], key, side="right"), lo + self.max_candidates)
            if hi > lo and ((self.sig[self.order[lo:hi, b]] == sig).mean(axis=1) >= THRESHOLD).any():
                return True
        return False
