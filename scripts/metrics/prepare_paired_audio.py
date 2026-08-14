#!/usr/bin/env python3
"""Create sample-aligned WAV pairs cropped to each pair's common minimum duration.

Paper correspondence — §Experiments ``Evaluation Metrics``: paired metrics
(PaSST-KL, SSIM, and boundary agreement) operate from time zero to the exact
common-minimum duration. This prevents an output-length difference from being
mistaken for a structural or perceptual difference.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import wave


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    return parser.parse_args()


def probe(path: Path) -> tuple[wave._wave_params, int]:
    with wave.open(str(path), "rb") as handle:
        return handle.getparams(), handle.getnframes()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_prefix(source: Path, destination: Path, frames: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    with wave.open(str(source), "rb") as reader, wave.open(str(temporary), "wb") as writer:
        writer.setparams(reader.getparams())
        remaining = frames
        while remaining:
            chunk_frames = min(remaining, 441_000)
            payload = reader.readframes(chunk_frames)
            if not payload:
                raise EOFError(f"Unexpected EOF while cropping {source}")
            writer.writeframesraw(payload)
            remaining -= chunk_frames
    temporary.replace(destination)


def stage(source: Path, destination: Path, frames: int, source_frames: int) -> str:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if frames == source_frames:
        destination.symlink_to(source.resolve())
        return "symlink_full_shorter_side"
    write_prefix(source, destination, frames)
    return "cropped_prefix"


def process_pair(args: tuple[Path, Path, Path, str]) -> dict[str, object]:
    generated, reference, output_root, name = args
    generated_params, generated_frames = probe(generated)
    reference_params, reference_frames = probe(reference)
    contract_generated = (
        generated_params.nchannels,
        generated_params.sampwidth,
        generated_params.framerate,
        generated_params.comptype,
    )
    contract_reference = (
        reference_params.nchannels,
        reference_params.sampwidth,
        reference_params.framerate,
        reference_params.comptype,
    )
    if contract_generated != contract_reference:
        raise ValueError(f"WAV contract mismatch for {name}: {generated_params} vs {reference_params}")
    channels, sample_width, sample_rate, compression = contract_generated
    if (channels, sample_width, sample_rate, compression) != (1, 2, 44_100, "NONE"):
        raise ValueError(f"Unexpected WAV contract for {name}: {contract_generated}")
    common_frames = min(generated_frames, reference_frames)
    generated_out = output_root / "generated" / name
    reference_out = output_root / "reference" / name
    generated_action = stage(generated, generated_out, common_frames, generated_frames)
    reference_action = stage(reference, reference_out, common_frames, reference_frames)
    return {
        "filename": name,
        "sample_rate_hz": sample_rate,
        "generated_frames": generated_frames,
        "reference_frames": reference_frames,
        "common_frames": common_frames,
        "generated_duration_sec": generated_frames / sample_rate,
        "reference_duration_sec": reference_frames / sample_rate,
        "common_duration_sec": common_frames / sample_rate,
        "generated_action": generated_action,
        "reference_action": reference_action,
        "generated_output_sha256": sha256(generated_out),
        "reference_output_sha256": sha256(reference_out),
    }


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    generated_dir = args.generated_dir.resolve()
    reference_dir = args.reference_dir.resolve()
    output_root = args.output_root.resolve()
    generated_names = sorted(path.name for path in generated_dir.glob("*.wav"))
    reference_names = sorted(path.name for path in reference_dir.glob("*.wav"))
    if not generated_names or generated_names != reference_names:
        raise ValueError("Generated/reference WAV filename sets must be nonempty and exact")
    output_root.mkdir(parents=True, exist_ok=True)
    tasks = [
        (generated_dir / name, reference_dir / name, output_root, name)
        for name in generated_names
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(process_pair, tasks))
    manifest = output_root / "manifest.jsonl"
    manifest.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    summary = {
        "policy": "crop_both_from_zero_to_common_min_duration",
        "count": len(rows),
        "generated_was_shorter": sum(
            row["generated_frames"] < row["reference_frames"] for row in rows
        ),
        "reference_was_shorter": sum(
            row["reference_frames"] < row["generated_frames"] for row in rows
        ),
        "equal_frames": sum(row["reference_frames"] == row["generated_frames"] for row in rows),
        "manifest_sha256": sha256(manifest),
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
