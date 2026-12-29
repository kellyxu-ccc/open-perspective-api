"""Configuration of the OpenPerspective model. Shipped with every exported checkpoint (trust_remote_code)."""
from transformers import PretrainedConfig


class OpenPerspectiveConfig(PretrainedConfig):
    """
    backbone: config of the encoder, as a dict (`AutoConfig.to_dict()`).
    arch: "v1" has one attribute layer for all languages; "langheads" has one attribute layer per language.
    has_language_head: a language-ID classifier over `lid_classes`.
    lid_input: what that classifier reads, "x" (the shared MLP output) or "pooled" (the mean-pooled encoder output).
    lid_hidden: units of its hidden layer (0: linear).
    attribute_languages: attribute -> languages in which it is supported.
    """

    model_type = "open_perspective"

    def __init__(self, backbone=None, arch="v1", pool="mean", mlp_dim=512, targets=None, langs=None, lid_classes=None,
                 has_language_head=True, lid_input="x", lid_hidden=0, max_length=256, attribute_languages=None,
                 **kwargs):
        super().__init__(**kwargs)
        self.backbone = backbone or {}
        self.arch = arch
        self.pool = pool
        self.mlp_dim = mlp_dim
        self.targets = targets or []
        self.langs = langs or []
        self.lid_classes = lid_classes or (list(self.langs) + ["other"])
        self.has_language_head = has_language_head
        self.lid_input = lid_input
        self.lid_hidden = lid_hidden
        self.max_length = max_length
        self.attribute_languages = attribute_languages or {}
