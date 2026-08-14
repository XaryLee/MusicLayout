#!/usr/bin/env python3
"""Compute AudioCraft-compatible PaSST KL for paired long-form audio.

Paper correspondence — §Experiments ``Evaluation Metrics``: common-minimum
pairs are windowed at the evaluator sample rate, mapped to AudioSet label
distributions by the pinned PaSST model, and compared with directed KL. The
cache stores predictions rather than scores so the computation is auditable.
"""

from __future__ import annotations

import argparse
import contextlib
from functools import partial
import importlib.metadata
import json
import os
from pathlib import Path
import time
from typing import Any, Iterator

import numpy as np


MODEL_SAMPLE_RATE = 32_000
WINDOW_SECONDS = 10.0
MIN_SEGMENT_SECONDS = 0.15
EPSILON = 1e-6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--generated-cache", type=Path)
    parser.add_argument("--reference-cache", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--overwrite-cache", action="store_true")
    return parser.parse_args()


def _audio_names(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.glob("*.wav"))


def _segment_spans(
    num_samples: int,
    *,
    window_samples: int,
    min_segment_samples: int,
) -> list[tuple[int, int]]:
    if num_samples <= 0:
        raise ValueError("Audio must contain at least one sample.")
    if window_samples <= 0 or min_segment_samples < 0:
        raise ValueError("Window size must be positive and minimum size non-negative.")
    return [
        (start, min(start + window_samples, num_samples))
        for start in range(0, num_samples, window_samples)
        if min(start + window_samples, num_samples) - start > min_segment_samples
    ]


@contextlib.contextmanager
def _patch_passt_stft() -> Iterator[None]:
    """Match AudioCraft's compatibility patch for recent PyTorch versions."""
    import torch

    old_stft = torch.stft
    torch.stft = partial(torch.stft, return_complex=False)
    try:
        yield
    finally:
        torch.stft = old_stft


def _save_cache(
    path: Path,
    names: list[str],
    offsets: np.ndarray,
    probabilities: np.ndarray,
    segment_durations: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        names=np.asarray(names),
        offsets=np.asarray(offsets, dtype=np.int64),
        probabilities=np.asarray(probabilities, dtype=np.float32),
        segment_durations=np.asarray(segment_durations, dtype=np.float32),
        metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
    )


def _load_cache(
    path: Path,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as payload:
        names = payload["names"].astype(str).tolist()
        offsets = np.asarray(payload["offsets"], dtype=np.int64)
        probabilities = np.asarray(payload["probabilities"], dtype=np.float32)
        segment_durations = np.asarray(payload["segment_durations"], dtype=np.float32)
        metadata = json.loads(str(payload["metadata"].item()))
    if offsets.shape != (len(names) + 1,) or offsets[0] != 0:
        raise ValueError(f"Invalid PaSST cache offsets: {path}")
    if offsets[-1] != len(probabilities) or len(segment_durations) != len(probabilities):
        raise ValueError(f"Invalid PaSST cache segment arrays: {path}")
    if probabilities.ndim != 2:
        raise ValueError(f"Invalid PaSST cache probability shape: {path}")
    return names, offsets, probabilities, segment_durations, metadata


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _load_model(device_name: str):
    try:
        from hear21passt.base import get_basic_model
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing hear21passt. Install the AudioCraft-pinned dependency with: "
            "pip install hear21passt"
        ) from exc

    import torch

    device = torch.device(device_name)
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        model = get_basic_model(mode="logits")
    model.eval().to(device)
    return model, device


def _predict_batches(model: Any, device: Any, chunks: list[Any], batch_size: int) -> np.ndarray:
    import torch

    window_samples = int(round(MODEL_SAMPLE_RATE * WINDOW_SECONDS))
    full_chunks = [chunk for chunk in chunks if chunk.numel() == window_samples]
    tail_chunks = [chunk for chunk in chunks if chunk.numel() != window_samples]
    outputs: list[np.ndarray] = []

    for start in range(0, len(full_chunks), batch_size):
        batch = torch.stack(full_chunks[start : start + batch_size]).to(device)
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            with torch.inference_mode(), _patch_passt_stft():
                logits = model(batch)
                outputs.append(torch.softmax(logits, dim=-1).cpu().float().numpy())
    for chunk in tail_chunks:
        with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
            with torch.inference_mode(), _patch_passt_stft():
                logits = model(chunk.unsqueeze(0).to(device))
                outputs.append(torch.softmax(logits, dim=-1).cpu().float().numpy())
    if not outputs:
        raise RuntimeError("No valid PaSST segments were provided.")
    return np.concatenate(outputs, axis=0)


def _extract_directory(
    directory: Path,
    *,
    cache: Path | None,
    overwrite_cache: bool,
    device_name: str,
    batch_size: int,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    names = _audio_names(directory)
    if not names:
        raise ValueError(f"No WAV files found in {directory}")
    expected_protocol = {
        "model": "hear21passt.base.get_basic_model(mode=logits)",
        "model_sample_rate_hz": MODEL_SAMPLE_RATE,
        "window_seconds": WINDOW_SECONDS,
        "min_segment_seconds": MIN_SEGMENT_SECONDS,
        "tail_padding": "none",
        "probability_transform": "softmax",
    }
    if cache and cache.exists() and not overwrite_cache:
        cached = _load_cache(cache)
        cached_names, _, _, _, metadata = cached
        if cached_names != names:
            raise ValueError(f"Cache filename set does not match {directory}: {cache}")
        mismatches = {
            key: {"cached": metadata.get(key), "expected": value}
            for key, value in expected_protocol.items()
            if metadata.get(key) != value
        }
        if mismatches:
            raise ValueError(f"PaSST cache protocol mismatch for {cache}: {mismatches}")
        return (*cached[:4], {**metadata, "cache_reused": True})

    if batch_size <= 0:
        raise ValueError("--batch-size must be positive.")

    import soundfile as sf
    import torch
    import torchaudio

    model, device = _load_model(device_name)
    window_samples = int(round(WINDOW_SECONDS * MODEL_SAMPLE_RATE))
    min_segment_samples = int(round(MIN_SEGMENT_SECONDS * MODEL_SAMPLE_RATE))
    offsets = [0]
    all_probabilities: list[np.ndarray] = []
    all_durations: list[float] = []
    total_audio_seconds = 0.0
    started = time.perf_counter()

    for name in names:
        waveform_np, disk_sample_rate = sf.read(
            directory / name,
            dtype="float32",
            always_2d=True,
        )
        waveform = torch.from_numpy(waveform_np).mean(dim=1)
        if disk_sample_rate != MODEL_SAMPLE_RATE:
            waveform = torchaudio.functional.resample(
                waveform,
                orig_freq=disk_sample_rate,
                new_freq=MODEL_SAMPLE_RATE,
            )
        total_audio_seconds += waveform.numel() / MODEL_SAMPLE_RATE
        spans = _segment_spans(
            waveform.numel(),
            window_samples=window_samples,
            min_segment_samples=min_segment_samples,
        )
        if not spans:
            raise ValueError(f"Audio is too short for PaSST: {directory / name}")
        chunks = [waveform[start:end] for start, end in spans]
        probabilities = _predict_batches(model, device, chunks, batch_size)
        if len(probabilities) != len(chunks):
            raise AssertionError("PaSST output count does not match segment count.")
        all_probabilities.append(probabilities)
        all_durations.extend(chunk.numel() / MODEL_SAMPLE_RATE for chunk in chunks)
        offsets.append(offsets[-1] + len(chunks))

    probabilities = np.concatenate(all_probabilities, axis=0)
    segment_durations = np.asarray(all_durations, dtype=np.float32)
    elapsed_seconds = time.perf_counter() - started
    metadata = {
        **expected_protocol,
        "hear21passt_version": _package_version("hear21passt"),
        "torch_version": _package_version("torch"),
        "file_count": len(names),
        "segment_count": len(probabilities),
        "audio_duration_seconds": total_audio_seconds,
        "elapsed_seconds": elapsed_seconds,
        "batch_size": batch_size,
        "cache_reused": False,
    }
    offsets_array = np.asarray(offsets, dtype=np.int64)
    if cache:
        _save_cache(
            cache,
            names,
            offsets_array,
            probabilities,
            segment_durations,
            metadata,
        )
    return names, offsets_array, probabilities, segment_durations, metadata


def _kl_divergence(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    if prediction.shape != target.shape:
        raise ValueError(f"Probability shape mismatch: {prediction.shape} vs {target.shape}")
    return np.sum(target * (np.log(target + EPSILON) - np.log(prediction + EPSILON)), axis=-1)


def _calculate_paired_kl(
    names: list[str],
    generated_offsets: np.ndarray,
    generated_probs: np.ndarray,
    reference_offsets: np.ndarray,
    reference_probs: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    rows: list[dict[str, Any]] = []
    all_ref_to_gen: list[np.ndarray] = []
    all_gen_to_ref: list[np.ndarray] = []
    for index, name in enumerate(names):
        generated = generated_probs[generated_offsets[index] : generated_offsets[index + 1]]
        reference = reference_probs[reference_offsets[index] : reference_offsets[index + 1]]
        if generated.shape != reference.shape:
            raise ValueError(
                f"PaSST segment mismatch for {name}: generated {generated.shape}, "
                f"reference {reference.shape}. Normalize paired durations before evaluation."
            )
        ref_to_gen = _kl_divergence(generated, reference)
        gen_to_ref = _kl_divergence(reference, generated)
        all_ref_to_gen.append(ref_to_gen)
        all_gen_to_ref.append(gen_to_ref)
        rows.append(
            {
                "filename": name,
                "segment_count": len(ref_to_gen),
                "kld_reference_to_generated": float(ref_to_gen.mean()),
                "kld_generated_to_reference": float(gen_to_ref.mean()),
                "kld_both": float(ref_to_gen.mean() + gen_to_ref.mean()),
            }
        )
    flat_ref_to_gen = np.concatenate(all_ref_to_gen)
    flat_gen_to_ref = np.concatenate(all_gen_to_ref)
    return rows, {
        "kld": float(flat_ref_to_gen.mean()),
        "kld_reference_to_generated": float(flat_ref_to_gen.mean()),
        "kld_generated_to_reference": float(flat_gen_to_ref.mean()),
        "kld_both": float(flat_ref_to_gen.mean() + flat_gen_to_ref.mean()),
        "item_balanced_kld": float(np.mean([row["kld_reference_to_generated"] for row in rows])),
    }


def main() -> None:
    args = parse_args()
    pipeline_started = time.perf_counter()
    generated = _extract_directory(
        args.generated_dir.resolve(),
        cache=args.generated_cache,
        overwrite_cache=args.overwrite_cache,
        device_name=args.device,
        batch_size=args.batch_size,
    )
    reference = _extract_directory(
        args.reference_dir.resolve(),
        cache=args.reference_cache,
        overwrite_cache=args.overwrite_cache,
        device_name=args.device,
        batch_size=args.batch_size,
    )
    generated_names, generated_offsets, generated_probs, _, generated_meta = generated
    reference_names, reference_offsets, reference_probs, _, reference_meta = reference
    if generated_names != reference_names:
        raise ValueError("Generated and reference WAV filenames must match exactly.")
    rows, scores = _calculate_paired_kl(
        generated_names,
        generated_offsets,
        generated_probs,
        reference_offsets,
        reference_probs,
    )
    summary = {
        "metric": "PaSST-KL",
        "direction": "lower_is_better",
        "primary": "kld = KL(reference || generated), segment-balanced",
        **scores,
        "n": len(rows),
        "segment_count": int(generated_offsets[-1]),
        "filename_alignment": "exact",
        "segment_alignment": "same within-file segment index; exact count required",
        "aggregation": "AudioCraft-compatible mean over all valid PaSST segments",
        "generated_extraction": generated_meta,
        "reference_extraction": reference_meta,
    }
    summary["elapsed_seconds"] = time.perf_counter() - pipeline_started
    result = {"summary": summary, "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
