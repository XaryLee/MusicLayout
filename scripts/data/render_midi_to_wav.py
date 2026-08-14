"""Render MIDI files to WAV using a SoundFont-backed FluidSynth path.

Paper correspondence — §Experiments ``Datasets``: render aligned audio for
symbolic FreeMIDI items before layout/code extraction. The renderer is data
preparation, not part of the proposed layout-planning model.

This script is intended for building weakly supervised MIDI/audio pairs for
MusicLayout. It deliberately uses ``PrettyMIDI.fluidsynth(..., sf2_path=...)``
instead of ``PrettyMIDI.synthesize()`` so the output is rendered through the
configured SoundFont.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pretty_midi
from scipy.io.wavfile import write


def iter_midi_files(midi_dir: Path) -> list[Path]:
    """Return MIDI files under ``midi_dir`` in deterministic order."""
    return sorted(
        path
        for pattern in ("*.mid", "*.midi", "*.MID", "*.MIDI")
        for path in midi_dir.rglob(pattern)
        if path.is_file()
    )


def float_audio_to_int16(audio: np.ndarray) -> np.ndarray:
    """Convert floating-point audio to int16 with peak-safe normalization."""
    if audio.size == 0:
        return np.zeros(1, dtype=np.int16)

    audio = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(audio)))
    if peak > 1.0:
        audio = audio / peak
    return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)


def render_one(
    midi_path: Path,
    output_path: Path,
    soundfont_path: Path,
    sample_rate: int,
    force: bool,
) -> tuple[str, float | None, str | None]:
    """Render one MIDI file and return (status, duration, error)."""
    if output_path.exists() and not force:
        return "SKIP_EXISTS", None, None

    try:
        pm = pretty_midi.PrettyMIDI(str(midi_path))
        audio = pm.fluidsynth(fs=sample_rate, sf2_path=str(soundfont_path))
        write(str(output_path), sample_rate, float_audio_to_int16(audio))
        return "OK", pm.get_end_time(), None
    except Exception as exc:  # pragma: no cover - CLI robustness
        return "ERROR", None, str(exc)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render MIDI files to WAV using a SoundFont-backed FluidSynth path."
    )
    parser.add_argument("--midi-dir", type=Path, default=Path("data/raw/midi"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/wav_real"))
    parser.add_argument(
        "--soundfont",
        type=Path,
        default=Path("soundfonts/MuseScore_General.sf2"),
        help="Path to an .sf2/.sf3 SoundFont file.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="If set, sample --limit files randomly but reproducibly.",
    )
    parser.add_argument("--sample-rate", type=int, default=44100)
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional TSV manifest with status for each attempted MIDI file.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.midi_dir.exists():
        print(f"MIDI directory not found: {args.midi_dir}", file=sys.stderr)
        return 2
    if not args.soundfont.exists():
        print(f"SoundFont not found: {args.soundfont}", file=sys.stderr)
        return 2

    midi_files = iter_midi_files(args.midi_dir)
    if args.random_seed is not None and args.limit is not None:
        rng = random.Random(args.random_seed)
        midi_files = rng.sample(midi_files, min(args.limit, len(midi_files)))
        midi_files.sort()
    elif args.limit is not None:
        midi_files = midi_files[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_fh = None
    if args.manifest is not None:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest_fh = args.manifest.open("w", encoding="utf-8")
        manifest_fh.write("status\tmidi_path\twav_path\tduration_sec\terror\n")

    ok = 0
    errors = 0
    try:
        for index, midi_path in enumerate(midi_files, start=1):
            wav_path = args.output_dir / f"{midi_path.stem}.wav"
            status, duration, error = render_one(
                midi_path, wav_path, args.soundfont, args.sample_rate, args.force
            )
            ok += status == "OK"
            errors += status == "ERROR"

            duration_text = "" if duration is None else f"{duration:.2f}"
            error_text = "" if error is None else error.replace("\t", " ").replace("\n", " ")
            line = f"{status}\t{midi_path}\t{wav_path}\t{duration_text}\t{error_text}"
            print(line)
            if manifest_fh is not None:
                manifest_fh.write(line + "\n")
                manifest_fh.flush()

            if index % 25 == 0:
                print(f"progress={index}/{len(midi_files)} ok={ok} errors={errors}")
    finally:
        if manifest_fh is not None:
            manifest_fh.close()

    print(f"done total={len(midi_files)} ok={ok} errors={errors} output_dir={args.output_dir}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
