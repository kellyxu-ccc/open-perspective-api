"""OpenPerspective model: encoder -> masked mean pooling -> shared MLP (one hidden layer, GELU) -> one logit per
attribute, plus a language-ID head. Scores are sigmoid(logits). Shipped with every exported checkpoint."""
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, PreTrainedModel
from transformers.utils import ModelOutput

try:
    from .configuration_open_perspective import OpenPerspectiveConfig
except ImportError:  # loaded as a plain module
    from configuration_open_perspective import OpenPerspectiveConfig


@dataclass
class OpenPerspectiveOutput(ModelOutput):
    logits: Optional[torch.FloatTensor] = None  # batch x attributes
    language_logits: Optional[torch.FloatTensor] = None  # batch x language classes
    pooled: Optional[torch.FloatTensor] = None  # batch x encoder width


def language_head(d_in, hidden, n_classes):
    if hidden:
        return nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, n_classes))
    return nn.Linear(d_in, n_classes)


class OpenPerspectiveModel(PreTrainedModel):
    config_class = OpenPerspectiveConfig
    base_model_prefix = "open_perspective"
    supports_gradient_checkpointing = False

    def __init__(self, config):
        super().__init__(config)
        backbone = dict(config.backbone)
        backbone.setdefault("reference_compile", False)
        backbone_config = AutoConfig.for_model(**backbone)
        self.enc = AutoModel.from_config(backbone_config)
        if getattr(self.enc, "pooler", None) is not None:
            self.enc.pooler = None  # unused (e.g. XLM-R)
        width = backbone_config.hidden_size
        n_targets = len(config.targets)
        self.mlp = nn.Sequential(nn.Linear(width, config.mlp_dim), nn.GELU(), nn.Dropout(0.1))
        if config.arch == "langheads":
            self.outs = nn.ModuleList(nn.Linear(config.mlp_dim, n_targets) for _ in config.langs)
        else:
            self.out = nn.Linear(config.mlp_dim, n_targets)
        if config.has_language_head:
            d_in = config.mlp_dim if config.lid_input == "x" else width
            self.lid_out = language_head(d_in, config.lid_hidden, len(config.lid_classes))
        self.post_init()

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids, attention_mask, language_ids=None, **kwargs):
        """language_ids ("langheads" only): index into config.langs of the attribute layer to use for each text.
        By default, the most probable supported language according to the language head."""
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        x = self.mlp(pooled)

        language_logits = None
        if self.config.has_language_head:
            # The language head is detached: its loss never reaches the encoder or the attribute layers.
            if self.config.lid_input == "x":
                language_logits = self.lid_out(x.detach()).float()
            else:  # fitted on float32 features, so it runs in float32 outside autocast
                with torch.autocast(device_type=pooled.device.type, enabled=False):
                    language_logits = self.lid_out(pooled.detach().float()).float()

        if self.config.arch == "langheads":
            weight = torch.stack([o.weight for o in self.outs])
            bias = torch.stack([o.bias for o in self.outs])
            z = (torch.einsum("bh,lth->blt", x, weight.to(x.dtype)) + bias.to(x.dtype)).float()
            if language_ids is None:
                language_ids = language_logits[:, : len(self.config.langs)].argmax(-1)
            logits = z[torch.arange(len(z), device=z.device), language_ids]
        else:
            logits = self.out(x).float()
        return OpenPerspectiveOutput(logits=logits, language_logits=language_logits, pooled=pooled)
