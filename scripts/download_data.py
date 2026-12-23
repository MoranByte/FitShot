"""Download the two upstream snapshots and verify each source hash."""
import argparse, hashlib, json, urllib.request
from pathlib import Path


def fetch(url, dest, expected):
    tmp = dest.with_suffix(dest.suffix + ".part")
    if not dest.exists():
        with urllib.request.urlopen(url, timeout=120) as stream, tmp.open("wb") as out:
            for block in iter(lambda: stream.read(2**20), b""):
                out.write(block)
    h = hashlib.sha256()
    with (dest if dest.exists() else tmp).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"Unexpected snapshot for {dest}")
    if not dest.exists():
        tmp.rename(dest)
    print(dest, h.hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["comment", "commit"])
    task = parser.parse_args().task
    spec = json.loads(Path("configs/datasets.json").read_text())
    folder = Path("data") / ("JCSD" if task == "comment" else "CommitBench")
    folder.mkdir(exist_ok=True, parents=True)
    if task == "comment":
        for name, item in spec["jcsd"].items():
            fetch(item["url"], folder / name, item["sha256"])
    else:
        for name, sha in spec["inputs"].items():
            if name.endswith(".csv"):
                fetch(
                    f"https://huggingface.co/datasets/Maxscha/commitbench/resolve/{spec['revision']}/{name}",
                    folder / name,
                    sha,
                )
