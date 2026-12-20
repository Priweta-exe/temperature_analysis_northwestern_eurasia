"""Verify the frozen ECA&D release and station selection."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def verify(data, output):
    frozen = json.loads(Path(__file__).with_name("samples.json").read_text())
    for name, digest in frozen["sha256"].items():
        with (data / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Different release: {name}")
    sample = pd.read_csv(output / "sample.csv", sep=";", decimal=",")
    for key in ("NB", "B"):
        part = sample[sample.Dataset == key]
        if sorted(part.STAID) != frozen[key] or sorted(part[part.Paired].STAID) != frozen["paired"]:
            raise ValueError(f"Station selection changed in {key}")
    if len(sample) != len(frozen["NB"]) + len(frozen["B"]):
        raise ValueError("Unexpected dataset")
    return sample


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(verify(args.data, args.output).groupby("Dataset").Paired.agg(["size", "sum"]))
