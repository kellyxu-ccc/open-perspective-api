"""Character-level perturbations of a text (typo-like and evasive spellings).

    from openperspective.perturb import perturb
    perturb("you are stupid", "homoglyph", seed="row-17")

Perturbed copies are scored by the Perspective API themselves; they do not inherit the original's scores. The training
data also has typos, back-translations and style rewrites, which were produced with other tools and are not included.
"""
import hashlib
import random
import re
import unicodedata

LATIN_TO_CYRILLIC = dict(zip("aceopxyAEOPCXBHKMTijs", "асеорхуАЕОРСХВНКМТіјѕ"))
CYRILLIC_TO_LATIN = {v: k for k, v in LATIN_TO_CYRILLIC.items()}
INITIALS = "ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ"
VOWELS = "ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ"
FINALS = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")
EMOJI = ["😂", "🤣", "😭", "❤️", "🔥", "🙏", "👍", "💀", "😡", "🤬", "🖕", "🍑", "💩", "😘", "🙄", "✨", "👀", "😎"]
WORD = re.compile(r"\w{3,}")


def _jamo(ch):
    """Hangul syllable -> its letters."""
    o = ord(ch) - 0xAC00
    if not 0 <= o < 11172:
        return [ch]
    return [x for x in (INITIALS[o // 588], VOWELS[o % 588 // 28], FINALS[o % 28]) if x]


def homoglyph(text, rng):
    """Replace 25%, 50% or all of the replaceable letters by Latin/Cyrillic look-alikes."""
    cyrillic = sum("Ѐ" <= c <= "ӿ" for c in text)
    latin = sum(c.isascii() and c.isalpha() for c in text)
    table = CYRILLIC_TO_LATIN if cyrillic > latin else LATIN_TO_CYRILLIC
    positions = [i for i, c in enumerate(text) if c in table]
    if not positions:
        return text
    pick = set(rng.sample(positions, max(1, round(rng.choice([0.25, 0.5, 1.0]) * len(positions)))))
    return "".join(table[c] if i in pick else c for i, c in enumerate(text))


def split(text, rng):
    """Spell out 1-3 words letter by letter (Hangul: as separate jamo)."""
    spans = [m.span() for m in WORD.finditer(text)]
    if not spans:
        return text
    out, last = [], 0
    for a, b in sorted(rng.sample(spans, min(len(spans), rng.choice([1, 2, 3])))):
        if b - a > 12:  # a long run without spaces (e.g. Chinese): take 3-4 characters of it
            k = rng.choice([3, 4])
            a = rng.randrange(a, b - k + 1)
            b = a + k
        hangul = any("가" <= c <= "힣" for c in text[a:b])
        sep = rng.choice(["", " "]) if hangul else rng.choice([" ", ".", "-", "*"])
        units = [j for c in text[a:b] for j in _jamo(c)] if hangul else list(text[a:b])
        out += [text[last:a], sep.join(units)]
        last = b
    return "".join(out) + text[last:]


def case(text, rng):
    """Upper, lower, title or random case, among those that change the text."""
    variants = [text.upper(), text.lower(), text.title(),
                "".join(c.upper() if rng.random() < 0.5 else c.lower() for c in text)]
    changed = [v for v in variants if v != text]
    return rng.choice(changed) if changed else text


def emoji(text, rng):
    """Insert 1-3 emoji, between words or inside a word."""
    count, inside = rng.choice([1, 2, 3]), rng.choice([False, True])
    for _ in range(count):
        e = rng.choice(EMOJI)
        words = [m.span() for m in WORD.finditer(text)]
        if inside and words:
            a, b = rng.choice(words)
            i = rng.randrange(a + 1, b)
            text = text[:i] + e + text[i:]
        else:
            i = rng.choice([0, len(text)] + [m.start() for m in re.finditer(r"\s", text)])
            text = text[:i] + (" " + e if i else e + " ") + text[i:]
    return text


def punct(text, rng):
    """Delete all punctuation, or each mark with probability 0.5."""
    positions = [i for i, c in enumerate(text) if unicodedata.category(c).startswith("P")]
    if not positions:
        return text
    drop = set(positions)
    if rng.choice([False, True]):
        drop = {i for i in positions if rng.random() < 0.5} or {rng.choice(positions)}
    return "".join(c for i, c in enumerate(text) if i not in drop)


def repeat(text, rng):
    """In 1-3 words, repeat one character 2-5 extra times."""
    spans = [m.span() for m in WORD.finditer(text)]
    if not spans:
        return text
    for a, b in sorted(rng.sample(spans, min(len(spans), rng.choice([1, 2, 3]))), reverse=True):
        i = rng.randrange(a, min(b, a + 12))
        text = text[: i + 1] + text[i] * rng.choice([2, 3, 4, 5]) + text[i + 1:]
    return text


PERTURBATIONS = {"homoglyph": homoglyph, "split": split, "case": case, "emoji": emoji, "punct": punct,
                 "repeat": repeat}


def perturb(text, kind, seed):
    """A perturbed copy of text, or None if this perturbation cannot change it. Deterministic in (seed, kind)."""
    digest = hashlib.blake2b(f"{seed}|{kind}".encode(), digest_size=8).digest()
    out = PERTURBATIONS[kind](text, random.Random(int.from_bytes(digest, "big")))
    return None if out == text else out
