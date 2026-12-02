"""Select reproducible, equally sized samples from the 2020 five-million tsume set."""

import argparse
import hashlib
import json
import random
import tempfile
import zipfile
from pathlib import Path


PLIES = (3, 5, 7, 9, 11)

def positive(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--per-class", type=positive, default=1000)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output directory already exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    manifest = {"format": "gps-tsume-sample-v1", "archive": args.archive.name,
                "archive_sha256": file_sha256(args.archive), "seed": args.seed,
                "positions_per_class": args.per_class, "files": {}}
    with zipfile.ZipFile(args.archive) as archive, tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        temp = Path(temporary)
        members = [item.filename for item in archive.infolist() if not item.is_dir()]
        expected = [f"mate{ply}.sfen" for ply in PLIES]
        if sorted(members) != sorted(expected):
            raise ValueError(f"unexpected archive members: {members!r}")
        for ply in PLIES:
            name = f"mate{ply}.sfen"
            with archive.open(name) as source:
                total = sum(1 for _ in source)
            if args.per_class > total:
                raise ValueError(f"{name}: sample {args.per_class} exceeds {total} positions")
            selected = sorted(rng.sample(range(1, total + 1), args.per_class))
            indices = set(selected)
            output = temp / name
            count = written = 0
            with archive.open(name) as source, output.open("w", encoding="ascii", newline="\n") as dest:
                for count, raw in enumerate(source, 1):
                    if count in indices:
                        sfen = raw.decode("ascii").strip()
                        if len(sfen.split()) != 4:
                            raise ValueError(f"{name}:{count}: invalid SFEN fields")
                        dest.write(sfen + "\n")
                        written += 1
            if count != total or written != args.per_class:
                raise ValueError(f"{name}: expected {total} lines, got {count}; selected {written}")
            manifest["files"][name] = {"source_count": total, "source_lines": selected,
                                       "sha256": file_sha256(output)}
            print(f"{name}: {count} lines, selected {written}", flush=True)
        (temp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temp.rename(args.output)


if __name__ == "__main__":
    main()
