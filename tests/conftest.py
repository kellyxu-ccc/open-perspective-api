import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import polars as pl
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import ModernBertConfig, ModernBertModel, PreTrainedTokenizerFast

from openperspective.attributes import ENGLISH_ONLY, TOXICITY

WORDS = {"en": "you are a kind person and this is good news for the town".split(),
         "de": "du bist ein guter Mensch und das ist gut für die Stadt".split()}
RUDE = {"en": "idiot", "de": "Dummkopf"}


@pytest.fixture(scope="session")
def corpus():
    """4,000 made-up texts whose scores depend on one rude word."""
    rng = np.random.default_rng(0)
    texts, scores = [], []
    for i in range(4000):
        lang = "en" if i % 3 else "de"
        rude = rng.random() < 0.5
        words = list(rng.choice(WORDS[lang], 12)) + [str(i)] + ([RUDE[lang]] * 3 if rude else [])
        rng.shuffle(words)
        domain = ["Blogs & reviews", "Other"][i % 2]
        texts.append({"uid": f"t{i}", "text": " ".join(words), "source": f"s{i % 5}", "dataset": f"d{i % 5}",
                      "domain": domain, "lang": lang, "group": f"g{i // 2}"})
        tox = 0.9 if rude else 0.1
        names = TOXICITY + (ENGLISH_ONLY if lang == "en" else [])
        scores.append({"uid": f"t{i}", "ok": True, "detected": [lang], "scores": {a: tox for a in names}})
    return pl.DataFrame(texts), scores


@pytest.fixture(scope="session")
def backbone(tmp_path_factory, corpus):
    """A tiny randomly initialized encoder with a word-level tokenizer."""
    folder = tmp_path_factory.mktemp("backbone")
    tok = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
    tok.train_from_iterator(corpus[0]["text"], trainers.WordLevelTrainer(vocab_size=200, special_tokens=special))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
                                   sep_token="[SEP]", model_input_names=["input_ids", "attention_mask"])
    fast.save_pretrained(folder)
    config = ModernBertConfig(vocab_size=200, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                              num_attention_heads=2, max_position_embeddings=128, pad_token_id=0, cls_token_id=2,
                              sep_token_id=3, bos_token_id=2, eos_token_id=3)
    torch.manual_seed(int(os.environ.get("TEST_SEED", 0)))
    ModernBertModel(config).save_pretrained(folder)
    return str(folder)
