#!/usr/bin/env python3
"""Compute FAD and paired-mel SSIM using the paper's evaluation protocol.

Paper correspondence — §Experiments ``Evaluation Metrics``: FAD reads complete
normalized clips, while SSIM is invoked only on common-minimum paired clips.
The explicit modes avoid conflating the two distinct comparison supports.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sampling-rate", type=int, choices=(16_000, 32_000), default=32_000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--vggish-repo",
        type=Path,
        default=Path(os.environ.get("MUSICLAYOUT_VGGISH_REPO", "third_party/torchvggish")),
        help="Local torchvggish source directory used for offline FAD model loading.",
    )
    parser.add_argument(
        "--fad-audio-workers",
        type=int,
        default=0,
        help="FAD audio DataLoader workers. Zero is the robust full-run default.",
    )
    parser.add_argument(
        "--metrics",
        default="fad,ssim",
        help="Comma-separated metrics to run: fad, ssim.",
    )
    parser.add_argument(
        "--recalculate-fad",
        action="store_true",
        help=(
            "Ignore adjacent FAD embedding caches. Leave disabled for final "
            "multi-system runs so each dataset's reference cache is reused."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.fad_audio_workers < 0:
        raise ValueError("--fad-audio-workers must be non-negative")
    metrics = {value.strip() for value in args.metrics.split(",") if value.strip()}
    unknown_metrics = metrics - {"fad", "ssim"}
    if unknown_metrics:
        raise ValueError(f"Unknown metrics: {sorted(unknown_metrics)}")
    import numpy as np
    import soundfile as sf
    from audioldm_eval import audio as Audio
    from audioldm_eval.datasets.load_mel import MelPairedDataset
    from audioldm_eval.metrics.fad import FrechetAudioDistance

    class OfflineFrechetAudioDistance(FrechetAudioDistance):
        """FAD with local VGGish loading and safe multi-GPU output handling."""

        def __init__(self, repo: Path, target_device: torch.device, audio_workers: int):
            if not repo.is_dir() or not (repo / "hubconf.py").is_file():
                raise FileNotFoundError(f"Local VGGish source directory is incomplete: {repo}")
            self.model = torch.hub.load(
                str(repo), "vggish", source="local", device=target_device, trust_repo=True
            )
            self.model.postprocess = False
            self.model.embeddings = torch.nn.Sequential(
                *list(self.model.embeddings.children())[:-1]
            )
            self.model.eval()
            self.verbose = True
            self.audio_load_worker = audio_workers

        def load_audio_data(self, path: str):
            return DataLoader(
                WaveDataset(path, 16_000, limit_num=None),
                batch_size=1,
                sampler=None,
                num_workers=self.audio_load_worker,
            )

        def get_embeddings(self, path: str, sr: int = 16_000, limit_num=None):
            del sr, limit_num
            embeddings = []
            for index, batch in enumerate(self.load_audio_data(path), start=1):
                embedding = self.model.forward(batch[0][0, 0].numpy(), 16_000)
                embeddings.append(embedding.detach().cpu().numpy())
                if index % 100 == 0:
                    print(f"VGGISH_PROGRESS path={path} files={index}", flush=True)
            if not embeddings:
                raise ValueError(f"VGGish produced no embeddings for {path}")
            return np.concatenate(embeddings, axis=0)

    generated_dir = args.generated_dir.resolve()
    reference_dir = args.reference_dir.resolve()
    generated_names = sorted(path.name for path in generated_dir.glob("*.wav"))
    reference_names = sorted(path.name for path in reference_dir.glob("*.wav"))
    if len(generated_names) < 2 or generated_names != reference_names:
        raise ValueError("Metrics require at least two paired WAV files with matching names")
    audio_paths = [
        *(generated_dir / name for name in generated_names),
        *(reference_dir / name for name in reference_names),
    ]
    contracts = {
        (info.format, info.subtype, info.samplerate, info.channels)
        for info in (sf.info(str(path)) for path in audio_paths)
    }
    expected_contract = {("WAV", "PCM_16", 44_100, 1)}
    if contracts != expected_contract:
        raise ValueError(f"Unexpected disk audio contracts: {sorted(contracts)}")

    device = torch.device(args.device)
    same_name = generated_names == reference_names

    values = {}
    timings = {}
    if "fad" in metrics:
        torch.multiprocessing.set_sharing_strategy("file_system")
        started = time.perf_counter()
        frechet = OfflineFrechetAudioDistance(
            args.vggish_repo.resolve(),
            device,
            args.fad_audio_workers,
        )
        values.update(
            frechet.score(
                str(generated_dir),
                str(reference_dir),
                recalculate=args.recalculate_fad,
            )
        )
        timings["fad_seconds"] = time.perf_counter() - started
    if "ssim" in metrics:
        started = time.perf_counter()
        if args.sampling_rate == 16_000:
            stft = Audio.TacotronSTFT(512, 160, 512, 64, 16_000, 50, 8_000)
        else:
            stft = Audio.TacotronSTFT(1024, 320, 1024, 64, 32_000, 50, 14_000)
        paired_loader = DataLoader(
            MelPairedDataset(
                str(generated_dir),
                str(reference_dir),
                stft,
                args.sampling_rate,
                None,
                None,
            ),
            batch_size=1,
            num_workers=0,
        )
        values.update(
            EvaluationHelper.calculate_psnr_ssim(
                None,
                paired_loader,
                same_name=same_name,
            )
        )
        timings["ssim_seconds"] = time.perf_counter() - started

    result = {
        "status": "compatible",
        "input_file_count": len(generated_names),
        "disk_audio_contract": {
            "container": "wav",
            "sample_rate_hz": 44_100,
            "channels": 1,
            "codec": "pcm_s16le",
        },
        "audioldm_eval": {
            "configured_sampling_rate_hz": args.sampling_rate,
            "device": str(device),
            "internal_resampling": True,
            "vggish_load_source": str(args.vggish_repo.resolve()) if "fad" in metrics else None,
            "fad_audio_workers": args.fad_audio_workers if "fad" in metrics else None,
            "metrics": sorted(metrics),
            **values,
            "timings": timings,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
