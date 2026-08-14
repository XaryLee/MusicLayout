#!/usr/bin/env python3
"""Create a deterministic 90% train / 10% development split.

Paper correspondence — §Experiments ``Datasets`` and ``Implementation
Details``: this is intentionally run after context-length filtering, uses the
fixed paper seed, rounds ``N * 0.1`` for development, and creates no test
partition. It therefore reproduces the reported final-artifact split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260501)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line]
    if len(rows) < 10:
        raise ValueError("At least 10 records are required for a 9:1 split.")
    if len({str(row["song_id"]) for row in rows}) != len(rows):
        raise ValueError("song_id values must be unique.")

    def rank(row: dict) -> tuple[str, str]:
        song_id = str(row["song_id"])
        digest = hashlib.sha256(f"{args.seed}:{song_id}".encode()).hexdigest()
        return digest, song_id

    dev_count = round(len(rows) * 0.1)
    dev_ids = {str(row["song_id"]) for row in sorted(rows, key=rank)[:dev_count]}
    for row in rows:
        row["split"] = "dev" if str(row["song_id"]) in dev_ids else "train"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(json.dumps({"total": len(rows), "train": len(rows) - dev_count, "dev": dev_count}))


if __name__ == "__main__":
    main()
