import argparse, json, hashlib
from pathlib import Path
from . import prepare_commitbench, prepare_jcsd


def prepare(task, source, dest, config, split):
    spec = json.loads((config / "datasets.json").read_text())
    name = (
        split + ".jsonl"
        if task == "comment"
        else ("val" if split == "valid" else split) + ".csv"
    )
    official = task == "comment" and (source / f"jcsd_{split}.token.code").exists()
    expected = {name: spec["inputs"][name]}
    if official:
        expected = {
            k: v["sha256"]
            for k, v in spec["jcsd"].items()
            if k.startswith(f"jcsd_{split}.")
        }
    for path, digest in expected.items():
        with (source / path).open("rb") as f:
            h = hashlib.sha256()
            for b in iter(lambda: f.read(2**20), b""):
                h.update(b)
        if h.hexdigest() != digest:
            raise ValueError(f"Unexpected source snapshot: {path}")
    if official:
        rows = prepare_jcsd.official(source, split, config)
    elif task == "comment":
        rows = prepare_jcsd.rows(source, split)
    else:
        rows = prepare_commitbench.rows(source, split, config)
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / (split + ".jsonl")
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".partial")
    h = hashlib.sha256()
    with tmp.open("w", encoding="utf-8") as out:
        for count, r in enumerate(rows, 1):
            h.update(
                json.dumps([r["code"], r["nl"]], ensure_ascii=False).encode() + b"\n"
            )
            print(json.dumps(r, ensure_ascii=False), file=out)
    if dict(count=count, sha256=h.hexdigest()) != spec["splits"][task + "_" + split]:
        raise ValueError(f"Split mismatch: {split}")
    tmp.rename(path)
    print(task, split, count, h.hexdigest(), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("task", choices=["comment", "commit"])
    a.add_argument("source", type=Path)
    a.add_argument("dest", type=Path)
    a.add_argument("--config", type=Path, default=Path("configs"))
    args = a.parse_args()
    for split in ("test", "valid", "train"):
        prepare(args.task, args.source, args.dest, args.config, split)
