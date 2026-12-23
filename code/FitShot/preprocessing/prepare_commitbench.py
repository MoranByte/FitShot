"""Restore the retained Java rows from the original CommitBench CSV files."""
import csv, re, sys

PATTERNS = [
    "^git-svn-id:\\s*.+$",
    "^Created by MOE:\\s*.+$",
    "^MOE_MIGRATED_REVID\\s*=.+$",
    "^RELNOTES:\\s*N/A\\s*$",
    "^(?:Signed-off-by|Co-authored-by|Reviewed-by):\\s*.+$",
]


def clean(row):
    original = row["message"]
    removed = []
    lines = []
    for line in original.splitlines():
        if any(re.fullmatch(p, line.strip(), re.I) for p in PATTERNS):
            removed.append(line)
        else:
            lines.append(line)
    if removed:
        while lines and (
            not lines[-1].strip() or re.fullmatch(r"[-=*]{3,}", lines[-1].strip())
        ):
            lines.pop()
    message = "\n".join(lines).strip() if removed else original.strip()
    return message


def rows(root, split, config):
    csv.field_size_limit(sys.maxsize)
    name = "val" if split == "valid" else split
    order = list(map(int, (config / f"commit_{split}.txt").read_text().splitlines()))
    keep = set(order)
    with (root / f"{name}.csv").open(newline="", encoding="utf-8") as f:
        selected = {i: r for i, r in enumerate(csv.DictReader(f)) if i in keep}
    if len(selected) != len(order):
        raise ValueError("Invalid CSV row manifest")
    for idx, i in enumerate(order):
        r = selected[i]
        yield dict(
            idx=idx,
            id="commitbench:" + r["project"] + ":" + r["hash"],
            code=r["diff"],
            nl=clean(r),
        )
