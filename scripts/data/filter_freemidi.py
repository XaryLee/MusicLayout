#!/usr/bin/env python3
"""Select FreeMIDI files by duration and non-empty PrettyMIDI instruments.

Paper correspondence — §Experiments ``Datasets``: this writes the auditable
FreeMIDI selection manifest using the duration and instrument-count constraints
of the corpus used for MusicLayout supervision; it never modifies raw MIDI.

An instrument is a ``pretty_midi.Instrument`` with at least one note. This is
the same instrument representation used by the MusicLayout dataset builder;
it is deliberately not the raw Standard MIDI file-track count.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--midi-dir", type=Path, required=True)
    parser.add_argument("--kept-manifest", type=Path, required=True)
    parser.add_argument("--min-duration-sec", type=float, default=120.0)
    parser.add_argument("--max-duration-sec", type=float, default=360.0)
    parser.add_argument("--min-instruments", type=int, default=2)
    parser.add_argument("--max-instruments", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import pretty_midi
    except ImportError as error:
        raise SystemExit("pretty_midi is required; run this script in the musiclayout environment.") from error
    if not args.midi_dir.is_dir():
        raise SystemExit(f"MIDI directory does not exist: {args.midi_dir}")
    if not 0 <= args.min_duration_sec <= args.max_duration_sec:
        raise SystemExit("Require 0 <= --min-duration-sec <= --max-duration-sec.")
    if not 0 <= args.min_instruments <= args.max_instruments:
        raise SystemExit("Require 0 <= --min-instruments <= --max-instruments.")

    source = args.midi_dir.resolve()
    manifest = args.kept_manifest.resolve()
    if manifest.is_relative_to(source):
        raise SystemExit("--kept-manifest must be outside --midi-dir.")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()

    paths = sorted(
        path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in {".mid", ".midi"}
    )
    with manifest.open("w", encoding="utf-8") as output:
        for path in paths:
            counts["scanned"] += 1
            try:
                midi = pretty_midi.PrettyMIDI(str(path))
                duration = float(midi.get_end_time())
                if not math.isfinite(duration):
                    raise ValueError("non-finite duration")
                instruments = sum(bool(instrument.notes) for instrument in midi.instruments)
            except (OSError, EOFError, ValueError, OverflowError) as error:
                counts["invalid"] += 1
                counts["excluded"] += 1
                print(f"EXCLUDED invalid: {path.relative_to(source)} ({error})")
                continue

            duration_bad = not args.min_duration_sec <= duration <= args.max_duration_sec
            instruments_bad = not args.min_instruments <= instruments <= args.max_instruments
            if duration_bad or instruments_bad:
                counts["excluded"] += 1
                counts["duration"] += duration_bad
                counts["instruments"] += instruments_bad
                continue
            output.write(json.dumps({
                "path": str(path.relative_to(source)),
                "duration_sec": round(duration, 6),
                "instrument_count": instruments,
            }) + "\n")
            counts["kept"] += 1

    print(f"Scanned: {counts['scanned']}")
    print(f"Kept: {counts['kept']}")
    print(f"Excluded: {counts['excluded']}")
    print(f"  duration outside range: {counts['duration']}")
    print(f"  instrument count outside range: {counts['instruments']}")
    print(f"  invalid MIDI: {counts['invalid']}")


if __name__ == "__main__":
    main()
