import pytest

from openperspective.perturb import PERTURBATIONS, perturb

TEXT = "You are such a stupid person, really!"


@pytest.mark.parametrize("kind", PERTURBATIONS)
def test_changes_text_reproducibly(kind):
    out = perturb(TEXT, kind, seed="a")
    assert out and out != TEXT
    assert out == perturb(TEXT, kind, seed="a")


def test_nothing_to_change():
    assert perturb("你好", "homoglyph", seed=1) is None
    assert perturb("no marks", "punct", seed=1) is None


def test_hangul_is_split_into_jamo():
    outs = {perturb("바보같은", "split", seed=s) for s in range(20)}
    assert any("ㅂ" in o for o in outs if o)
