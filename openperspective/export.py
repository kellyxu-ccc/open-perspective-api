"""Turn a run into a self-contained Hugging Face checkpoint.

    python -m openperspective.export --run runs/research_lid --out exported/open-perspective

The folder has the weights, tokenizer, model code, inference.py and server.py, and loads with
AutoModel.from_pretrained(folder, trust_remote_code=True) or OpenPerspective(folder). It can be uploaded as it is with
`hf upload <repository> <folder>`.
"""
import argparse
import json
import shutil
from pathlib import Path

from safetensors.torch import save_file

from .train import load_run

CODE = ["configuration_open_perspective.py", "modeling_open_perspective.py", "inference.py", "server.py"]


def export(run, out):
    out = Path(out)
    model, tokenizer = load_run(run)
    out.mkdir(parents=True)
    config = model.config.to_dict()
    config["architectures"] = ["OpenPerspectiveModel"]
    config["auto_map"] = {"AutoConfig": "configuration_open_perspective.OpenPerspectiveConfig",
                          "AutoModel": "modeling_open_perspective.OpenPerspectiveModel"}
    (out / "config.json").write_text(json.dumps(config, indent=1))
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, out / "model.safetensors",
              metadata={"format": "pt"})
    tokenizer.save_pretrained(out)
    for name in CODE:
        shutil.copy(Path(__file__).parent / name, out / name)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    print(export(a.run, a.out))


if __name__ == "__main__":
    main()
