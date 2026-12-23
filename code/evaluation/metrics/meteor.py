import re, subprocess, tempfile
from pathlib import Path


def normalized(s, task):
    if task == "comment":
        s = re.sub(r"[0-9]+\t", "", s, 1)
    return " ".join(s.strip().lower().split()) or "<empty>"


def meteor(pred, gold, jar):
    jar = Path(jar).resolve(strict=True)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "p"
        g = Path(td) / "g"
        p.write_text("\n".join(pred) + "\n")
        g.write_text("\n".join(gold) + "\n")
        r = subprocess.run(
            ["java", "-Xmx2G", "-jar", str(jar), str(p), str(g), "-l", "en", "-norm"],
            cwd=jar.parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=900,
        )
    values = [
        float(x)
        for x in re.findall(
            r"^Segment\s+\d+\s+score:\s*([\d.eE+-]+)\s*$", r.stdout, re.M
        )
    ]
    if len(values) != len(pred):
        raise ValueError("Missing METEOR scores")
    return values
