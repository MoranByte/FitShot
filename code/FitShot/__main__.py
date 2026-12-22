"""Select demonstrations from a stream of cached losses."""
import argparse
import json
from . import select


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=argparse.FileType("r", encoding="utf-8"))
    args = parser.parse_args()
    protocol = None
    for line_number, line in enumerate(args.input, 1):
        try:
            row = json.loads(line)
            source = row["protocol"]
            if (
                not isinstance(source, str)
                or not source.strip()
                or source != (protocol or source)
            ):
                raise ValueError("Missing or inconsistent scoring protocol")
            protocol = source
            n = int(select([row["code_nll"]], [row["prefix_nll"]])[0])
            print(json.dumps(dict(id=row["id"], n=n, protocol=source)))
        except (TypeError, KeyError, ValueError) as error:
            parser.error(f"line {line_number} — {error}")


if __name__ == "__main__":
    main()
