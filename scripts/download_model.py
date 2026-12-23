"""Download one pinned snapshot after accepting its upstream terms."""
import argparse
from pathlib import Path
import yaml
from huggingface_hub import snapshot_download

if __name__ == "__main__":
    spec = yaml.safe_load(Path("configs/models.yaml").read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=list(spec))
    entry = spec[p.parse_args().key]
    snapshot_download(
        entry["repository"],
        revision=entry["revision"],
        local_dir=Path("models") / entry["name"],
        allow_patterns=[
            "*.py",
            "*.json",
            "*.model",
            "*.safetensors",
            "*.txt",
            "*.tiktoken",
            "*.jinja",
            "LICENSE*",
            "README.md",
        ],
    )
