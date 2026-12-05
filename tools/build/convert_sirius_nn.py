"""Reheader the 2026-11-19 Sirius network for YaneuraOu CYF Progress8."""

import argparse
import hashlib
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

from nnue_dummy_gen import SFNN_HASH_VALUE, write_header

ARCH = "SFNN_HALFKAHM2_CYF_THREATFULL_NEE_EK_1024_15_64_PROGRESS8"
VERSION = 0x36544659
SIRIUS_SHA256 = "2d2f8e941dc7a69372f629ef5404959bcac88a15324f825470b804c3932ada2e"


def convert(source: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"destination already exists: {destination}")
    with source.open("rb") as src:
        header = src.read(12)
        if header != struct.pack("<III", 0x7AF32F16, 0x684F7658, 0):
            raise ValueError("unexpected Sirius header")
        digest = hashlib.sha256(header)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            with temp_path.open("wb") as out:
                write_header(out, SFNN_HASH_VALUE, ARCH, version=VERSION)
                while block := src.read(1024 * 1024):
                    digest.update(block)
                    out.write(block)
            if digest.hexdigest() != SIRIUS_SHA256:
                raise ValueError("input does not match the supported Sirius nn.bin")
            # Publish only a complete file, without overwriting an existing model.
            os.link(temp_path, destination)
        finally:
            temp_path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        convert(args.source, args.destination)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
