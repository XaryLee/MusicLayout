"""
Extract 5Hz audio codes from WAV files using ACE-Step's tokenizer.

Loads ACE-Step's DiT model (which contains the tokenizer/detokenizer) and VAE,
processes each WAV file, and saves the resulting integer code sequence as JSON.

Usage:
    python -m musiclayout.extract_audio_codes \
        --manifest data/layout_source/pairs_manifest.jsonl \
        --output-dir data/audio_codes_5hz \
        --acestep-root third_party/ACE-Step-1.5 \
        --config acestep-v15-turbo \
        --device cpu

Paper correspondence — ``Layout-Guided Autoregressive Generation``
(§Methodology): applies the frozen ACE-Step tokenizer to each aligned waveform.
The 5-Hz output is the audio suffix ``a`` in the c/l/a sequence; no tokenizer
parameters are learned in this preparation step.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import List


logger = logging.getLogger(__name__)


def extract_codes_for_wav(
    handler,
    wav_path: str,
) -> List[int]:
    """Extract 5Hz audio codes from a single WAV file.

    Uses the same tokenization path as ACE-Step's convert_src_audio_to_codes:
      1. Load and resample audio
      2. Encode through VAE to latents
      3. Tokenize latents to discrete codes

    Returns:
        List of integer codes (0-63999).
    """
    import re

    codes_string = handler.convert_src_audio_to_codes(wav_path)
    if codes_string.startswith("❌"):
        raise RuntimeError(f"Audio code extraction failed: {codes_string}")

    codes = [int(x) for x in re.findall(r"<\|audio_code_(\d+)\|>", codes_string)]
    if not codes:
        raise RuntimeError(f"No audio codes extracted from {wav_path}")

    return codes


def run_extraction(
    manifest_path: str,
    output_dir: str,
    acestep_root: str,
    config_path: str = "acestep-v15-turbo",
    device: str = "cpu",
):
    """Extract audio codes for all WAV files in the manifest."""
    os.makedirs(output_dir, exist_ok=True)

    # Add ACE-Step to path
    acestep_root = str(Path(acestep_root).resolve())
    if acestep_root not in sys.path:
        sys.path.insert(0, acestep_root)

    from acestep.handler import AceStepHandler

    # Initialize handler with DiT model + VAE (needed for tokenization)
    handler = AceStepHandler()
    status, success = handler.initialize_service(
        project_root=acestep_root,
        config_path=config_path,
        device=device,
        offload_to_cpu=(device == "cpu"),
    )
    if not success:
        raise RuntimeError(f"Failed to initialize ACE-Step: {status}")
    logger.info(f"ACE-Step initialized: {status}")

    # Load manifest
    with open(manifest_path) as f:
        pairs = [json.loads(line) for line in f if line.strip()]

    logger.info(f"Processing {len(pairs)} WAV files...")

    results = {}
    for i, pair in enumerate(pairs):
        pair_id = pair["pair_id"]
        wav_path = pair["wav_path"]
        out_path = os.path.join(output_dir, f"{pair_id}.codes.json")

        if os.path.exists(out_path):
            logger.info(f"[{i+1}/{len(pairs)}] Skip (exists): {pair_id}")
            continue

        if not os.path.exists(wav_path):
            logger.warning(f"[{i+1}/{len(pairs)}] WAV not found: {wav_path}")
            continue

        try:
            codes = extract_codes_for_wav(handler, wav_path)
            duration_sec = pair.get("duration_wav_sec", 0)
            expected_codes = int(duration_sec * 5)  # 5Hz rate

            with open(out_path, "w") as fout:
                json.dump(
                    {
                        "pair_id": pair_id,
                        "num_codes": len(codes),
                        "expected_codes": expected_codes,
                        "duration_sec": duration_sec,
                        "codes": codes,
                    },
                    fout,
                )

            logger.info(
                f"[{i+1}/{len(pairs)}] {pair_id}: {len(codes)} codes "
                f"(expected ~{expected_codes} for {duration_sec:.1f}s)"
            )
            results[pair_id] = len(codes)

        except Exception as e:
            logger.error(f"[{i+1}/{len(pairs)}] Failed {pair_id}: {e}")

    logger.info(f"Extraction complete: {len(results)}/{len(pairs)} succeeded")
    return results


def main():
    parser = argparse.ArgumentParser(description="Extract 5Hz audio codes from WAV files")
    parser.add_argument("--manifest", required=True, help="Path to pairs_manifest.jsonl")
    parser.add_argument("--output-dir", required=True, help="Output directory for .codes.json files")
    parser.add_argument(
        "--acestep-root",
        default="third_party/ACE-Step-1.5",
        help="ACE-Step project root",
    )
    parser.add_argument("--config", default="acestep-v15-turbo", help="ACE-Step config name")
    parser.add_argument("--device", default="cpu", help="Device (cpu/cuda/mps)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    run_extraction(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        acestep_root=args.acestep_root,
        config_path=args.config,
        device=args.device,
    )


if __name__ == "__main__":
    main()
