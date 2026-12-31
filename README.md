# OpenPerspectiveAPI

Code for **OpenPerspectiveAPI** ([paper](https://arxiv.org/abs/2612.48737)), a family of open models distilled from Google Jigsaw's
[Perspective API](https://perspectiveapi.com), which is scheduled to shut down at the end of 2026.

The model is a 140M-parameter multilingual encoder ([mmBERT-small](https://huggingface.co/jhu-clsp/mmBERT-small)) with one
output per attribute. It predicts 20 of the API's attributes on the API's 0–1 scale:

| Group | Attributes | Languages |
|---|---|---|
| Toxicity | `TOXICITY` `SEVERE_TOXICITY` `IDENTITY_ATTACK` `INSULT` `PROFANITY` `THREAT` | ar cs de en es fr hi hi-Latn id it ja ko nl pl pt ru sv zh |
| Sexual/romantic | `SEXUALLY_EXPLICIT` `FLIRTATION` | en |
| Bridging | `AFFINITY` `COMPASSION` `CURIOSITY` `NUANCE` `PERSONAL_STORY` `REASONING` `RESPECT` | en |
| Divisive | `FEARMONGERING` `GENERALIZATION` `SCAPEGOATING` `MORAL_OUTRAGE` `ALIENATION` | en |

It also detects the language of a text, as the API does.

> [!WARNING]
> The model reproduces the Perspective API, including its errors and documented biases. A low error means that it agrees
> with the API, not that the scores are correct. Do not use the scores as the only basis for moderating people, and
> validate them on your own data.

## Use the model

```bash
pip install -e .
```

```python
from openperspective.inference import OpenPerspective

op = OpenPerspective()  # downloads the model from Hugging Face; a repository name or local folder also works
op.score(["you are an idiot", "thanks for the help"])       # every attribute, 0-1
op.analyze(["du bist ein Idiot"])                           # response in the Perspective API's format
```

The model reads the first 256 tokens of a text, so split long documents.

### As a drop-in replacement for the API

```bash
pip install -e ".[server]"
python -m openperspective.server --port 8000
```

The server implements `POST /v1alpha1/comments:analyze` with the Perspective API's request and response format, so
existing clients only need a new URL. `POST /v1/score` scores a batch of texts per request.

```bash
curl localhost:8000/v1alpha1/comments:analyze -H 'Content-Type: application/json' \
  -d '{"comment": {"text": "you are an idiot"}, "requestedAttributes": {"TOXICITY": {}, "INSULT": {}}}'
```

## Train a model

```bash
pip install -e ".[train]"
```

1. **Collect scores.** `perspective_client` sends texts to the Perspective API with one or more keys, within their
   quota, and can be stopped and restarted. This needs the API, so it only works until the shutdown.

   ```bash
   python -m openperspective.perspective_client texts/*.parquet --keys keys.txt --out scores/
   ```

2. **Build the splits.** Removes duplicates, limits large sources, sets whole datasets aside, splits by thread, document
   or conversation, and removes copies of evaluation texts from the training data.

   ```bash
   python -m openperspective.prepare_data --texts texts/*.parquet --scores scores/*.jsonl --out data/v1 \
     --heldout hackernews toxic_ru_okru oasst2 nsmc light holistic_bias clinton_emails "dolma3_pool · informational"
   ```

3. **Train.** The defaults are the settings of the released model.

   ```bash
   torchrun --standalone --nproc_per_node 4 -m openperspective.train --data data/v1 --out runs/research
   ```

4. **Refit the language head** on the frozen encoder (the attribute scores do not change), and **export**.

   ```bash
   python -m openperspective.fit_language_head --run runs/research --data data/v1 --out runs/research_lid
   python -m openperspective.export --run runs/research_lid --out exported/open-perspective
   ```

`python -m openperspective.<command> --help` describes each step and its input format. Other models in the paper use the
same command with these options:

| Model | Options of `openperspective.train` |
|---|---|
| Larger encoder | `--backbone jhu-clsp/mmBERT-base` |
| Other model family | `--backbone FacebookAI/xlm-roberta-base --lr 1e-4` |
| One output layer per language | `--arch langheads` |
| Variants for less restrictive use | `--train-index` and `--val-index` with the rows whose datasets allow that use |

## Evaluate

```bash
python -m openperspective.predict --run runs/research_lid --split data/v1/test --out pred/research.parquet
python -m openperspective.evaluate --data data/v1 --split test --pred pred/research.parquet --out report.json
python -m openperspective.evaluate --data data/v1 --split test --median --out median.json      # text-free baseline
python -m openperspective.predict --baseline detoxify --split data/v1/test --out pred/detoxify.parquet
python -m openperspective.evaluate_human labels.parquet --models api openp detoxify --pairs openp:api
```

`evaluate` reports the mean absolute error against the API by attribute group, language, domain and dataset.
`evaluate_human` compares models with human labels.

## Case studies

[`case_studies/`](case_studies) repeats two published analyses with the current Perspective API and with our model
(`pip install -e ".[train]"`; the commands are at the top of each file):

- `helm_ranking.py`: the ranking of 37 language models by toxicity in HELM
  ([Liang et al., 2023](https://arxiv.org/abs/2211.09110); [Pozzobon et al., 2023](https://arxiv.org/abs/2304.12397)).
- `wikipedia_removals.py`: how often toxic comments on Wikipedia talk pages are removed within a day
  ([Hua et al., 2018](https://aclanthology.org/D18-1305/)).

## Results of the paper

[`paper/results.ipynb`](paper/results.ipynb) computes all results tables and statistics of the paper. It downloads the
[released scores](https://huggingface.co/datasets/open-perspective/open-perspective-api-scores) by itself and needs
no texts, no PyTorch and no GPU; see [`paper/README.md`](paper/README.md).

## Data

[`data/`](data) lists the datasets we used. The identifiers, metadata and scores of all texts are in the dataset
[open-perspective-api-scores](https://huggingface.co/datasets/open-perspective/open-perspective-api-scores). We do
not release any texts.

## Repository

| Path | Content |
|---|---|
| `openperspective/inference.py`, `server.py` | inference and the API-compatible server (also shipped with every model) |
| `openperspective/modeling_open_perspective.py` | the model |
| `openperspective/perspective_client.py`, `prepare_data.py`, `dedup.py`, `perturb.py` | scores, splits, duplicates, perturbed texts |
| `openperspective/train.py`, `fit_language_head.py`, `export.py` | training |
| `openperspective/predict.py`, `evaluate.py`, `evaluate_human.py`, `metrics.py` | evaluation |
| `case_studies/`, `paper/` | the case studies, and the notebook with all results of the paper |
| `tests/` | `pip install -e ".[server,train,dev]" && pytest` (small random models; no download, no GPU) |

## License

The code is released under the [MIT license](LICENSE). The [identifiers, metadata and
scores](https://huggingface.co/datasets/open-perspective/open-perspective-api-scores) are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); every source dataset keeps its own license. The models have
their own licenses, given on their Hugging Face pages.

## Citation

```bibtex
@misc{xu2026openperspectiveapi,
  title         = {OpenPerspectiveAPI: Open Distillations of the Perspective API},
  author        = {Xu, Hewen and Mire, Joel and Sap, Maarten},
  year          = {2026},
  eprint        = {2612.48737},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.48737}
}
```
