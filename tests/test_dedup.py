import random

from openperspective.dedup import DuplicateIndex, exact_key

BASE = ("The council met on Tuesday to discuss the new bridge, and most of the people who spoke said that the plan "
        "was too expensive for a town of this size, although a few of them liked the design. ")


def test_exact_key_keeps_case_and_width():
    assert exact_key("a  b\u200b") == exact_key(" a b")
    assert exact_key("caf\u0065\u0301") == exact_key("caf\u00e9")
    assert exact_key("IDIOT") != exact_key("idiot")
    assert exact_key("\uff21\uff22") != exact_key("AB")


def test_index_finds_copies():
    rng = random.Random(0)
    words = BASE.split()
    texts = [" ".join(rng.sample(words, len(words))) + f" {i}" for i in range(300)]
    index = DuplicateIndex([BASE * 3] + texts)
    assert index.contains(BASE.upper() * 3)  # normalization
    assert index.contains(BASE * 3 + "Really.")  # near copy
    assert index.contains(texts[17])
    assert not index.contains("An entirely different sentence about cooking rice with vegetables at home.")
    assert not index.contains(BASE.replace("bridge", "school").replace("Tuesday", "Friday").replace("town", "city"))


def test_short_and_empty_texts():
    index = DuplicateIndex(["hi", ""])
    assert index.contains("HI ") and index.contains(" ")
    assert not index.contains("ho")
    assert not DuplicateIndex([]).contains("hi")
