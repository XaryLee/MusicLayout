#!/usr/bin/env python3
"""Build a small MusicLayout batch-processing dataset from MIDI/WAV pairs.

This script implements a MIDI-led pipeline:
1. Scan same-stem MIDI/WAV pairs.
2. Validate alignment and estimate a MIDI->audio time scale.
3. Extract bar-level segments and role attributes from MIDI.
4. Export aligned real-audio segment clips.
5. Generate template descriptions and optionally call Qwen audio captioning.
6. Write song-level layout JSONL plus QC reports.

The implementation is intentionally self-contained so it can run in the
`musiclayout` conda environment with minimal dependencies.

Paper correspondence — ``MusicLayout Representation`` (§Methodology) and
§Experiments ``Datasets``: the pipeline derives the released MusicLayout supervision
from MIDI, not model predictions. It computes bar features, combines change
and repetition evidence to form time-aligned segments, clusters recurring
segments into material families, and emits the role/texture/change attributes
that are serialized by ``musiclayout.schema``.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import statistics
import sys
import textwrap
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pretty_midi
from scipy.io import wavfile
from scipy.signal import resample_poly
from musiclayout.schema import serialize_song, texture_role_names

try:
    import ruptures as rpt
except ImportError:  # pragma: no cover
    rpt = None


SECTION_LABELS = [
    "intro",
    "verse",
    "chorus",
    "bridge",
    "break",
    "transition",
    "outro",
    "instrumental",
]

ROLE_PRIORITY = ["drums", "bass", "lead", "pad", "vocal_like", "other"]
ROLE_KEYWORDS = {
    "drums": ["drum", "drums", "percussion", "kick", "snare", "hi-hat", "cymbal"],
    "bass": ["bass", "bassline", "sub-bass", "low-end"],
    "lead": ["lead", "melody", "solo", "hook", "lead line"],
    "pad": ["pad", "sustained layer", "wash", "atmospheric bed"],
    "vocal_like": ["choir", "voice-like", "vocal", "chant"],
}
NAME_HINTS = {
    "drums": ["drum", "perc", "kick", "snare", "hat", "cym", "tom"],
    "bass": ["bass", "sub"],
    "lead": [
        "lead",
        "mel",
        "solo",
        "flute",
        "bell",
        "piano",
        "guitar",
        "gtr",
        "koto",
        "horn",
        "trump",
        "tromb",
        "sax",
        "arp",
        "arpeg",
    ],
    "pad": ["pad", "string", "strings", "choir", "wash", "synth", "ensemble"],
    "vocal_like": ["voice", "vocal", "vox", "choir"],
}


def slugify_instrument_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def midi_program_name(program: int) -> str:
    try:
        return pretty_midi.program_to_instrument_name(int(program))
    except (IndexError, ValueError):
        return f"program {program}"


def exact_instrument_label(instrument: pretty_midi.Instrument) -> str:
    program = int(instrument.program)
    if instrument.is_drum:
        return f"drum_program_{program:03d}"
    name = slugify_instrument_name(midi_program_name(program))
    return f"program_{program:03d}_{name}"


@dataclass
class PairItem:
    pair_id: str
    midi_path: Path
    wav_path: Path


@dataclass
class Segment:
    index: int
    start_bar: int
    end_bar: int
    midi_start_sec: float
    midi_end_sec: float
    start_sec: float
    end_sec: float
    label: str = "instrumental"
    label_confidence: float = 0.5
    roles: Optional[List[dict]] = None
    descriptive_profile: Optional[dict] = None
    family_id: Optional[str] = None
    family_role: str = "unique"
    repeat_neighbors: Optional[List[str]] = None
    structural_profile: Optional[dict] = None
    label_candidate_qwen: Optional[str] = None
    label_rationale_qwen: Optional[str] = None
    instrument_spans: Optional[List[dict]] = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build MusicLayout dataset artifacts.")
    parser.add_argument("--midi-dir", default="data/raw/midi", help="Input MIDI directory.")
    parser.add_argument("--wav-dir", default="output/wav_real", help="Input real WAV directory.")
    parser.add_argument(
        "--output-root", default="data/layout_source", help="Root directory for generated artifacts."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of matched pairs to process.",
    )
    parser.add_argument(
        "--song-filter",
        nargs="*",
        default=None,
        help="Optional list of stems to process, for example VANGELISalpha LittleBitMore.",
    )
    parser.add_argument(
        "--selection-manifest",
        type=Path,
        help="Optional JSONL from scripts/data/filter_freemidi.py; only listed MIDI files are used.",
    )
    parser.add_argument(
        "--qwen",
        action="store_true",
        help="Enable Qwen audio captioning when DASHSCOPE_API_KEY is configured.",
    )
    parser.add_argument(
        "--qwen-max-segments",
        type=int,
        default=3,
        help="Maximum segments per song sent to Qwen in one run.",
    )
    parser.add_argument(
        "--qwen-base-url",
        default=os.getenv("QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
        help="DashScope OpenAI-compatible base URL.",
    )
    parser.add_argument(
        "--qwen-model",
        default=os.getenv("QWEN_AUDIO_MODEL", "qwen3-omni-30b-a3b-captioner"),
        help="Qwen audio understanding model.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate outputs even if clip files already exist.",
    )
    parser.add_argument(
        "--skip-segment-audio",
        action="store_true",
        help="Skip exporting per-segment audio clips when only layout metadata is needed.",
    )
    return parser.parse_args()


def ensure_dirs(output_root: Path) -> Dict[str, Path]:
    paths = {
        "root": output_root,
        "layout_jsonl": output_root / "layout_jsonl",
        "segment_audio": output_root / "segment_audio",
        "qc_reports": output_root / "qc_reports",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def scan_pairs(midi_dir: Path, wav_dir: Path, song_filter: Optional[Sequence[str]]) -> List[PairItem]:
    midi_by_stem = {path.stem: path for path in midi_dir.rglob("*.mid")}
    wav_by_stem = {path.stem: path for path in wav_dir.rglob("*.wav")}
    shared_stems = sorted(set(midi_by_stem) & set(wav_by_stem))
    if song_filter:
        wanted = set(song_filter)
        shared_stems = [stem for stem in shared_stems if stem in wanted]
    return [
        PairItem(pair_id=stem, midi_path=midi_by_stem[stem], wav_path=wav_by_stem[stem])
        for stem in shared_stems
    ]


def read_wav_info(wav_path: Path) -> dict:
    with wave.open(str(wav_path), "rb") as wav_file:
        frames = wav_file.getnframes()
        sr = wav_file.getframerate()
        duration = frames / float(sr)
        return {
            "sample_rate": sr,
            "channels": wav_file.getnchannels(),
            "sample_width": wav_file.getsampwidth(),
            "frame_count": frames,
            "duration_sec": duration,
        }


def classify_role(instrument: pretty_midi.Instrument) -> str:
    if instrument.is_drum:
        return "drums"
    name = instrument.name.strip().lower()
    if name:
        for role in ("bass", "vocal_like", "pad", "lead"):
            if any(hint in name for hint in NAME_HINTS[role]):
                return role
    program = instrument.program
    if 32 <= program <= 39:
        return "bass"
    if program in {52, 53, 54}:
        return "vocal_like"
    if 0 <= program <= 15:
        return "lead"
    if 16 <= program <= 23:
        return "pad"
    if 24 <= program <= 31:
        return "lead"
    if 40 <= program <= 47:
        return "lead"
    if 48 <= program <= 51:
        return "pad"
    if 88 <= program <= 95:
        return "pad"
    if program in {48, 49, 50, 51}:
        return "pad"
    if (56 <= program <= 87) or (104 <= program <= 119):
        return "lead"
    return "other"


def get_tempo_map(pm: pretty_midi.PrettyMIDI) -> List[dict]:
    tempo_times, tempos = pm.get_tempo_changes()
    if len(tempo_times) == 0:
        return [{"time": 0.0, "bpm": 120.0}]
    return [{"time": round(float(t), 6), "bpm": round(float(bpm), 3)} for t, bpm in zip(tempo_times, tempos)]


def get_time_signature(pm: pretty_midi.PrettyMIDI) -> str:
    if pm.time_signature_changes:
        ts = pm.time_signature_changes[0]
        return f"{ts.numerator}/{ts.denominator}"
    return "4/4"


# Mapping from pretty_midi key_number to note name (0=C, 1=Db, ..., 11=B).
_KEY_NUMBER_TO_NOTE = [
    "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B",
]


def get_key_signature(pm: pretty_midi.PrettyMIDI) -> str:
    """Extract key signature from MIDI metadata.

    Returns a string like "C Major", "G Minor", or "unknown" if no key signature
    event is found. pretty_midi only exposes key_number; we default the mode
    to Major.
    """
    if pm.key_signature_changes:
        kn = pm.key_signature_changes[0].key_number
        if 0 <= kn < len(_KEY_NUMBER_TO_NOTE):
            return f"{_KEY_NUMBER_TO_NOTE[kn]} Major"
    return "unknown"


def get_genre_from_midi_path(midi_path: str) -> str:
    """Derive genre from the MIDI file's parent directory name.

    FreeMIDI is organized as raw_midi/<genre>/<hash>.mid, so the immediate
    parent directory is the genre label.
    """
    parent_name = Path(midi_path).parent.name
    # Known noise directory names used as containers, not genres.
    _NOISE_PARENTS = {"raw_midi", "merged_midi", "freemidi", ".", ""}
    if parent_name.lower() in _NOISE_PARENTS:
        return "unknown"
    return parent_name


def get_downbeat_bars(pm: pretty_midi.PrettyMIDI) -> List[Tuple[float, float]]:
    downbeats = list(pm.get_downbeats())
    end_time = float(pm.get_end_time())
    if not downbeats:
        beats = list(pm.get_beats())
        if not beats:
            return [(0.0, end_time)]
        downbeats = [0.0]
        step = 4
        for index in range(step, len(beats), step):
            downbeats.append(float(beats[index]))
    if downbeats[0] > 1e-3:
        downbeats = [0.0] + downbeats
    if downbeats[-1] < end_time:
        downbeats = downbeats + [end_time]
    bars: List[Tuple[float, float]] = []
    for start, end in zip(downbeats[:-1], downbeats[1:]):
        if end - start > 1e-3:
            bars.append((float(start), float(end)))
    if not bars:
        bars.append((0.0, end_time))
    return bars


def get_beats_with_end(pm: pretty_midi.PrettyMIDI) -> List[float]:
    beats = list(pm.get_beats())
    end_time = float(pm.get_end_time())
    if not beats:
        return [0.0, end_time]
    if beats[0] > 1e-3:
        beats = [0.0] + beats
    if beats[-1] < end_time:
        beats = beats + [end_time]
    return [float(item) for item in beats]


def overlap_duration(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    return max(0.0, min(end_a, end_b) - max(start_a, start_b))


def collect_bar_features(
    pm: pretty_midi.PrettyMIDI, bars: Sequence[Tuple[float, float]]
) -> Tuple[List[dict], Dict[str, dict]]:
    role_to_programs: Dict[str, List[int]] = {role: [] for role in ROLE_PRIORITY}
    role_note_totals: Dict[str, int] = {role: 0 for role in ROLE_PRIORITY}
    bar_features: List[dict] = []

    for instrument in pm.instruments:
        role = classify_role(instrument)
        role_to_programs[role].append(instrument.program)
        role_note_totals[role] += len(instrument.notes)

    for start, end in bars:
        duration = max(end - start, 1e-6)
        role_features: Dict[str, dict] = {}
        total_onsets = 0
        total_energy_values: List[float] = []
        total_pitches: List[float] = []
        active_roles = 0

        for role in ROLE_PRIORITY:
            onsets = 0
            note_count = 0
            velocities: List[int] = []
            pitches: List[int] = []
            active_duration = 0.0
            for instrument in pm.instruments:
                if classify_role(instrument) != role:
                    continue
                for note in instrument.notes:
                    if note.end <= start or note.start >= end:
                        continue
                    note_count += 1
                    clipped = overlap_duration(note.start, note.end, start, end)
                    active_duration += clipped
                    pitches.append(note.pitch)
                    velocities.append(note.velocity)
                    if start <= note.start < end:
                        onsets += 1
            if note_count > 0:
                active_roles += 1
                total_onsets += onsets
                total_energy_values.extend(velocities)
                total_pitches.extend(pitches)
            role_features[role] = {
                "onsets": onsets,
                "note_count": note_count,
                "active_ratio": min(active_duration / duration, 1.0),
                "pitch_median": float(np.median(pitches)) if pitches else None,
                "velocity_mean": float(np.mean(velocities)) if velocities else None,
            }

        bar_features.append(
            {
                "start": start,
                "end": end,
                "duration": duration,
                "total_onsets": total_onsets,
                "overall_density": total_onsets / duration,
                "overall_energy": float(np.mean(total_energy_values)) / 127.0 if total_energy_values else 0.0,
                "overall_pitch": float(np.median(total_pitches)) if total_pitches else 60.0,
                "active_roles": active_roles,
                "role_features": role_features,
            }
        )

    dataset_stats = {
        "role_note_totals": role_note_totals,
        "role_programs": role_to_programs,
        "density_values": [item["overall_density"] for item in bar_features],
        "energy_values": [item["overall_energy"] for item in bar_features],
        "pitch_values": [item["overall_pitch"] for item in bar_features],
    }
    return bar_features, dataset_stats


def collect_window_features(
    pm: pretty_midi.PrettyMIDI, windows: Sequence[Tuple[float, float]]
) -> List[dict]:
    features: List[dict] = []
    for start, end in windows:
        duration = max(end - start, 1e-6)
        role_features: Dict[str, dict] = {}
        total_onsets = 0
        total_energy_values: List[float] = []
        total_pitches: List[float] = []
        active_roles = 0
        for role in ROLE_PRIORITY:
            onsets = 0
            note_count = 0
            velocities: List[int] = []
            pitches: List[int] = []
            active_duration = 0.0
            for instrument in pm.instruments:
                if classify_role(instrument) != role:
                    continue
                for note in instrument.notes:
                    if note.end <= start or note.start >= end:
                        continue
                    note_count += 1
                    clipped = overlap_duration(note.start, note.end, start, end)
                    active_duration += clipped
                    pitches.append(note.pitch)
                    velocities.append(note.velocity)
                    if start <= note.start < end:
                        onsets += 1
            if note_count > 0:
                active_roles += 1
                total_onsets += onsets
                total_energy_values.extend(velocities)
                total_pitches.extend(pitches)
            role_features[role] = {
                "onsets": onsets,
                "note_count": note_count,
                "active_ratio": min(active_duration / duration, 1.0),
                "pitch_median": float(np.median(pitches)) if pitches else None,
                "velocity_mean": float(np.mean(velocities)) if velocities else None,
            }
        features.append(
            {
                "start": start,
                "end": end,
                "duration": duration,
                "total_onsets": total_onsets,
                "overall_density": total_onsets / duration,
                "overall_energy": float(np.mean(total_energy_values)) / 127.0 if total_energy_values else 0.0,
                "overall_pitch": float(np.median(total_pitches)) if total_pitches else 60.0,
                "active_roles": active_roles,
                "role_features": role_features,
            }
        )
    return features


def bar_signature(bar_feature: dict) -> np.ndarray:
    role_vector = [bar_feature["role_features"][role]["active_ratio"] for role in ROLE_PRIORITY]
    return np.array(
        [
            bar_feature["overall_density"],
            bar_feature["overall_energy"],
            bar_feature["overall_pitch"] / 127.0,
            bar_feature["active_roles"] / 6.0,
            *role_vector,
        ],
        dtype=float,
    )


def segment_signature(bar_slice: Sequence[dict]) -> np.ndarray:
    if not bar_slice:
        return np.zeros(14, dtype=float)
    density = float(np.mean([bar["overall_density"] for bar in bar_slice]))
    energy = float(np.mean([bar["overall_energy"] for bar in bar_slice]))
    pitch = float(np.mean([bar["overall_pitch"] for bar in bar_slice]))
    active_roles = float(np.mean([bar["active_roles"] for bar in bar_slice]))
    role_activities = [float(np.mean([bar["role_features"][role]["active_ratio"] for bar in bar_slice])) for role in ROLE_PRIORITY]
    role_onsets = [float(np.mean([bar["role_features"][role]["onsets"] for bar in bar_slice])) for role in ROLE_PRIORITY]
    return np.array(
        [density, energy, pitch / 127.0, active_roles / 6.0, *role_activities, *role_onsets[:4]],
        dtype=float,
    )


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = np.linalg.norm(left)
    right_norm = np.linalg.norm(right)
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return float(np.dot(left, right) / (left_norm * right_norm))


def safe_mean(values: Sequence[float], default: float = 0.0) -> float:
    return float(np.mean(values)) if values else default


def bar_slice_signature(bar_features: Sequence[dict], start_bar: int, end_bar: int) -> np.ndarray:
    if end_bar <= start_bar:
        return np.zeros(10, dtype=float)
    signatures = [bar_signature(item) for item in bar_features[start_bar:end_bar]]
    if not signatures:
        return np.zeros(10, dtype=float)
    return np.mean(np.stack(signatures), axis=0)


def contiguous_groups(indices: Sequence[int]) -> List[Tuple[int, int]]:
    if not indices:
        return []
    groups: List[Tuple[int, int]] = []
    start = indices[0]
    prev = indices[0]
    for index in indices[1:]:
        if index == prev + 1:
            prev = index
            continue
        groups.append((start, prev + 1))
        start = index
        prev = index
    groups.append((start, prev + 1))
    return groups


def role_activity_shift(left_bar: dict, right_bar: dict) -> float:
    return sum(
        abs(left_bar["role_features"][role]["active_ratio"] - right_bar["role_features"][role]["active_ratio"])
        for role in ROLE_PRIORITY
    )


def build_boundary_support_scores(
    bar_features: Sequence[dict], change_scores: Sequence[float], ruptures_boundaries: Sequence[int]
) -> List[float]:
    supported = list(change_scores)
    ruptures_set = set(ruptures_boundaries)
    for index in range(1, len(bar_features)):
        if index in ruptures_set:
            supported[index] += 0.18
        if bar_features[index - 1]["active_roles"] != bar_features[index]["active_roles"]:
            supported[index] += 0.08
        shift = role_activity_shift(bar_features[index - 1], bar_features[index])
        if shift >= 0.9:
            supported[index] += 0.06
        if min(bar_features[index - 1]["overall_density"], bar_features[index]["overall_density"]) < 0.08:
            supported[index] += 0.05
    return supported


def get_ruptures_boundaries(bar_features: Sequence[dict], audio_duration: float) -> List[int]:
    if rpt is None or len(bar_features) <= 3:
        return []
    vectors = np.stack([bar_signature(item) for item in bar_features])
    algo = rpt.Binseg(model="l2").fit(vectors)
    n_bkps = max(2, min(14, round(audio_duration / 26.0))) - 1
    predicted = algo.predict(n_bkps=n_bkps)
    return sorted({int(item) for item in predicted if 0 < int(item) < len(bar_features)})


def find_adjacent_repeat_split(
    bar_features: Sequence[dict], start_bar: int, end_bar: int, local_scores: Sequence[float]
) -> Optional[Tuple[int, float]]:
    seg_bar_count = end_bar - start_bar
    if seg_bar_count < 8:
        return None
    best_split: Optional[Tuple[int, float]] = None
    center = (start_bar + end_bar) / 2.0
    score_mean = safe_mean(local_scores[1:], 0.0)
    for boundary in range(start_bar + 2, end_bar - 2):
        left_bars = boundary - start_bar
        right_bars = end_bar - boundary
        if min(left_bars, right_bars) < 2:
            continue
        max_shared = min(left_bars, right_bars, 8)
        left_sig = bar_slice_signature(bar_features, boundary - max_shared, boundary)
        right_sig = bar_slice_signature(bar_features, boundary, boundary + max_shared)
        repeat_similarity = cosine_similarity(left_sig, right_sig)
        local_index = boundary - start_bar
        boundary_score = local_scores[local_index] if 0 <= local_index < len(local_scores) else 0.0
        center_bonus = max(0.0, 1.0 - abs(boundary - center) / max(seg_bar_count / 2.0, 1.0))
        score = repeat_similarity * 0.75 + min(boundary_score, score_mean * 1.5) * 0.25 + center_bonus * 0.08
        if repeat_similarity < 0.88:
            continue
        if best_split is None or score > best_split[1]:
            best_split = (boundary, score)
    return best_split


def insert_micro_boundaries(
    boundaries: Sequence[int],
    bars: Sequence[Tuple[float, float]],
    bar_features: Sequence[dict],
) -> List[int]:
    final_boundaries = [boundaries[0]]
    for start_bar, end_bar in zip(boundaries[:-1], boundaries[1:]):
        seg_duration = bars[end_bar - 1][1] - bars[start_bar][0]
        seg_bar_count = end_bar - start_bar
        final_boundaries.append(end_bar)
        if seg_duration < 16.0 or seg_bar_count < 6:
            continue
        local_scores = compute_change_scores(bar_features[start_bar:end_bar])
        score_array = np.array(local_scores[1:], dtype=float) if len(local_scores) > 1 else np.array([0.0])
        threshold = float(np.mean(score_array) + 0.55 * np.std(score_array))
        candidate = None
        for local_index in sorted(range(1, len(local_scores)), key=lambda idx: local_scores[idx], reverse=True):
            absolute_boundary = start_bar + local_index
            left_duration = bars[absolute_boundary - 1][1] - bars[start_bar][0]
            right_duration = bars[end_bar - 1][1] - bars[absolute_boundary][0]
            if left_duration < 8.0 or right_duration < 8.0:
                continue
            if local_scores[local_index] < threshold:
                break
            if role_activity_shift(bar_features[absolute_boundary - 1], bar_features[absolute_boundary]) < 0.3:
                continue
            candidate = absolute_boundary
            break
        if candidate is not None and candidate not in final_boundaries:
            final_boundaries.insert(-1, candidate)
    return sorted(set(final_boundaries))


def refine_segment_boundaries_with_beats(
    segments: List[Segment],
    pm: pretty_midi.PrettyMIDI,
    bars: Sequence[Tuple[float, float]],
    bar_features: Sequence[dict],
    beat_times: Sequence[float],
    audio_duration: float,
) -> List[Segment]:
    if len(beat_times) < 3 or not segments:
        return segments
    beat_windows = list(zip(beat_times[:-1], beat_times[1:]))
    beat_features = collect_window_features(pm, beat_windows)
    refined: List[Segment] = []
    pending_segments = list(segments)
    while pending_segments:
        segment = pending_segments.pop(0)
        refined.append(segment)
        seg_duration = segment_duration(segment)
        if seg_duration < 16.0:
            continue
        if segment.start_bar != 0 and segment.start_sec > 1.0:
            continue

        candidate_indices = []
        min_left = 8.0
        min_right = 4.5 if segment.start_bar == 0 else 8.0
        for index, beat_time in enumerate(beat_times[1:-1], start=1):
            if not (segment.midi_start_sec + min_left <= beat_time <= segment.midi_end_sec - min_right):
                continue
            if segment.start_bar == 0 and beat_time < segment.midi_start_sec + seg_duration * 0.6:
                continue
            if not any(abs(bar_start - beat_time) < 1e-3 for bar_start, _ in bars[1:]):
                continue
            candidate_indices.append(index)
        if not candidate_indices:
            continue

        best_index = None
        best_score = -1.0
        for beat_index in candidate_indices:
            left = beat_features[beat_index - 1]
            right = beat_features[beat_index]
            change = role_activity_shift(left, right)
            density_delta = abs(left["overall_density"] - right["overall_density"])
            energy_delta = abs(left["overall_energy"] - right["overall_energy"])
            if change < 0.25 and density_delta < 0.4 and energy_delta < 0.08:
                continue
            boundary_time = beat_times[beat_index]
            split_bar = next((i for i, (bar_start, _) in enumerate(bars) if abs(bar_start - boundary_time) < 1e-3), None)
            if split_bar is None:
                continue
            left_context = bar_slice_signature(bar_features, max(segment.start_bar, split_bar - 2), split_bar)
            right_context = bar_slice_signature(bar_features, split_bar, min(segment.end_bar, split_bar + 2))
            later_context = bar_slice_signature(
                bar_features,
                min(segment.end_bar, split_bar + 1),
                min(segment.end_bar, split_bar + 3),
            )
            context_diff = float(np.linalg.norm(left_context - right_context))
            context_persistence = cosine_similarity(right_context, later_context) if np.linalg.norm(later_context) > 0 else 0.0
            target_time = segment.midi_start_sec + seg_duration * (0.72 if segment.start_bar == 0 else 0.5)
            center_bonus = max(0.0, 1.0 - abs(boundary_time - target_time) / max(seg_duration * 0.35, 1.0))
            structure_bonus = 0.0
            if segment.start_bar == 0:
                normalized_position = (boundary_time - segment.midi_start_sec) / max(seg_duration, 1e-6)
                if 0.62 <= normalized_position <= 0.82:
                    structure_bonus += 0.12
                if right["active_roles"] > left["active_roles"]:
                    structure_bonus += 0.08
                if right["overall_density"] > left["overall_density"] * 1.15:
                    structure_bonus += 0.06
            score = (
                change * 0.32
                + density_delta * 0.08
                + energy_delta * 0.06
                + min(context_diff / 2.0, 1.5) * 0.42
                + context_persistence * 0.12
                + center_bonus * 0.1
                + structure_bonus
            )
            if score > best_score:
                best_score = score
                best_index = beat_index

        if best_index is None or best_score < 0.38:
            continue

        split_time = beat_times[best_index]
        split_bar = next((i for i, (bar_start, _) in enumerate(bars) if abs(bar_start - split_time) < 1e-3), None)
        if split_bar is None or split_bar <= segment.start_bar or split_bar >= segment.end_bar:
            continue
        left_midi_duration = split_time - segment.midi_start_sec
        right_midi_duration = segment.midi_end_sec - split_time
        if left_midi_duration < min_left or right_midi_duration < min_right:
            continue
        time_scale = audio_duration / max(float(pm.get_end_time()), 1e-6)
        split_audio_time = min(audio_duration, split_time * time_scale)
        if split_audio_time - segment.start_sec < min_left or segment.end_sec - split_audio_time < min_right:
            continue

        left_segment = Segment(
            index=segment.index,
            start_bar=segment.start_bar,
            end_bar=split_bar,
            midi_start_sec=segment.midi_start_sec,
            midi_end_sec=round(float(split_time), 6),
            start_sec=segment.start_sec,
            end_sec=round(float(split_audio_time), 6),
        )
        right_segment = Segment(
            index=segment.index + 1,
            start_bar=split_bar,
            end_bar=segment.end_bar,
            midi_start_sec=round(float(split_time), 6),
            midi_end_sec=segment.midi_end_sec,
            start_sec=round(float(split_audio_time), 6),
            end_sec=segment.end_sec,
        )
        if pending_segments:
            next_segment = pending_segments[0]
            right_duration = segment_duration(right_segment)
            boundary_gap = abs(right_segment.end_sec - next_segment.start_sec)
            if right_duration < 8.0 or boundary_gap < 1e-3:
                right_segment.end_bar = next_segment.end_bar
                right_segment.midi_end_sec = next_segment.midi_end_sec
                right_segment.end_sec = next_segment.end_sec
                pending_segments = pending_segments[1:]
        refined[-1] = left_segment
        refined.append(right_segment)

    for index, segment in enumerate(refined):
        segment.index = index
    return refined


def build_segments_basic(
    bars: Sequence[Tuple[float, float]],
    bar_features: Sequence[dict],
    midi_duration: float,
    audio_duration: float,
) -> Tuple[List[Segment], dict]:
    bar_count = len(bars)
    if bar_count == 1:
        scale = audio_duration / max(midi_duration, 1e-6)
        segment = Segment(
            index=0,
            start_bar=0,
            end_bar=1,
            midi_start_sec=0.0,
            midi_end_sec=midi_duration,
            start_sec=0.0,
            end_sec=audio_duration,
        )
        return [segment], {"time_scale": scale, "change_scores": []}

    density_values = np.array([item["overall_density"] for item in bar_features], dtype=float)
    energy_values = np.array([item["overall_energy"] for item in bar_features], dtype=float)
    pitch_values = np.array([item["overall_pitch"] for item in bar_features], dtype=float)

    def normalize(values: np.ndarray) -> np.ndarray:
        if len(values) <= 1:
            return np.zeros_like(values)
        std = float(np.std(values))
        if std < 1e-6:
            return np.zeros_like(values)
        return (values - float(np.mean(values))) / std

    norm_density = normalize(density_values)
    norm_energy = normalize(energy_values)
    norm_pitch = normalize(pitch_values)

    change_scores: List[float] = [0.0]
    for index in range(1, bar_count):
        prev = bar_features[index - 1]
        curr = bar_features[index]
        role_delta = 0.0
        for role in ROLE_PRIORITY:
            role_delta += abs(
                curr["role_features"][role]["active_ratio"] - prev["role_features"][role]["active_ratio"]
            )
        score = (
            abs(norm_density[index] - norm_density[index - 1]) * 0.4
            + abs(norm_energy[index] - norm_energy[index - 1]) * 0.3
            + abs(norm_pitch[index] - norm_pitch[index - 1]) * 0.15
            + role_delta * 0.15
        )
        silence_bonus = 0.35 if min(prev["overall_density"], curr["overall_density"]) < 0.1 else 0.0
        change_scores.append(score + silence_bonus)

    score_array = np.array(change_scores[1:], dtype=float) if len(change_scores) > 1 else np.array([0.0])
    threshold = float(np.mean(score_array) + 0.65 * np.std(score_array))
    min_bars = 4
    target_segments = max(2, min(8, round(audio_duration / 45.0)))

    boundaries = [0]
    for index in sorted(range(1, bar_count - 1), key=lambda idx: change_scores[idx], reverse=True):
        if change_scores[index] < threshold:
            break
        if any(abs(index - existing) < min_bars for existing in boundaries):
            continue
        boundaries.append(index)
        if len(boundaries) >= target_segments:
            break
    boundaries.append(bar_count)
    boundaries = sorted(set(boundaries))

    refined: List[int] = [boundaries[0]]
    for boundary in boundaries[1:]:
        if boundary - refined[-1] < min_bars and boundary != bar_count:
            continue
        refined.append(boundary)
    if refined[-1] != bar_count:
        refined.append(bar_count)

    scale = audio_duration / max(midi_duration, 1e-6)
    segments: List[Segment] = []
    for index, (start_bar, end_bar) in enumerate(zip(refined[:-1], refined[1:])):
        midi_start = bars[start_bar][0]
        midi_end = bars[end_bar - 1][1]
        segment = Segment(
            index=index,
            start_bar=start_bar,
            end_bar=end_bar,
            midi_start_sec=round(float(midi_start), 6),
            midi_end_sec=round(float(midi_end), 6),
            start_sec=round(float(midi_start * scale), 6),
            end_sec=round(float(min(audio_duration, midi_end * scale)), 6),
        )
        segments.append(segment)

    for index in range(1, len(segments)):
        if segments[index].start_sec < segments[index - 1].end_sec:
            segments[index].start_sec = segments[index - 1].end_sec
    if segments:
        segments[0].start_sec = 0.0
        segments[-1].end_sec = round(audio_duration, 6)

    return segments, {"time_scale": scale, "change_scores": [round(score, 6) for score in change_scores]}


def compute_change_scores(bar_features: Sequence[dict]) -> List[float]:
    if len(bar_features) <= 1:
        return [0.0]

    density_values = np.array([item["overall_density"] for item in bar_features], dtype=float)
    energy_values = np.array([item["overall_energy"] for item in bar_features], dtype=float)
    pitch_values = np.array([item["overall_pitch"] for item in bar_features], dtype=float)

    def normalize(values: np.ndarray) -> np.ndarray:
        if len(values) <= 1:
            return np.zeros_like(values)
        std = float(np.std(values))
        if std < 1e-6:
            return np.zeros_like(values)
        return (values - float(np.mean(values))) / std

    norm_density = normalize(density_values)
    norm_energy = normalize(energy_values)
    norm_pitch = normalize(pitch_values)
    bar_vectors = [bar_signature(item) for item in bar_features]

    scores = [0.0]
    for index in range(1, len(bar_features)):
        prev = bar_features[index - 1]
        curr = bar_features[index]
        role_delta = sum(
            abs(curr["role_features"][role]["active_ratio"] - prev["role_features"][role]["active_ratio"])
            for role in ROLE_PRIORITY
        )
        entry_exit_count = sum(
            int((curr["role_features"][role]["active_ratio"] > 0.08) != (prev["role_features"][role]["active_ratio"] > 0.08))
            for role in ROLE_PRIORITY
        )
        immediate_similarity = cosine_similarity(bar_vectors[index - 1], bar_vectors[index])
        phrase_similarity = cosine_similarity(bar_vectors[index - 4], bar_vectors[index]) if index >= 4 else immediate_similarity
        pattern_break = max(0.0, 1.0 - phrase_similarity)
        score = (
            abs(norm_density[index] - norm_density[index - 1]) * 0.24
            + abs(norm_energy[index] - norm_energy[index - 1]) * 0.18
            + abs(norm_pitch[index] - norm_pitch[index - 1]) * 0.12
            + role_delta * 0.18
            + entry_exit_count * 0.10
            + (1.0 - immediate_similarity) * 0.08
            + pattern_break * 0.10
        )
        silence_bonus = 0.25 if min(prev["overall_density"], curr["overall_density"]) < 0.12 else 0.0
        scores.append(score + silence_bonus)
    return scores


def select_boundaries_from_scores(
    change_scores: Sequence[float],
    bar_count: int,
    min_bars: int,
    target_segments: int,
    threshold_scale: float,
) -> List[int]:
    if bar_count <= 1:
        return [0, bar_count]
    score_array = np.array(change_scores[1:], dtype=float) if len(change_scores) > 1 else np.array([0.0])
    threshold = float(np.mean(score_array) + threshold_scale * np.std(score_array))
    boundaries = [0]
    ranked = sorted(range(1, bar_count - 1), key=lambda idx: change_scores[idx], reverse=True)
    for index in ranked:
        if change_scores[index] < threshold:
            break
        if any(abs(index - existing) < min_bars for existing in boundaries):
            continue
        boundaries.append(index)
        if len(boundaries) >= target_segments:
            break
    boundaries.append(bar_count)
    boundaries = sorted(set(boundaries))

    refined = [boundaries[0]]
    for boundary in boundaries[1:]:
        if boundary != bar_count and boundary - refined[-1] < min_bars:
            continue
        refined.append(boundary)
    if refined[-1] != bar_count:
        refined.append(bar_count)
    return refined


def make_segments_from_boundaries(
    boundaries: Sequence[int],
    bars: Sequence[Tuple[float, float]],
    midi_duration: float,
    audio_duration: float,
) -> Tuple[List[Segment], float]:
    scale = audio_duration / max(midi_duration, 1e-6)
    segments: List[Segment] = []
    for index, (start_bar, end_bar) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        midi_start = bars[start_bar][0]
        midi_end = bars[end_bar - 1][1]
        segments.append(
            Segment(
                index=index,
                start_bar=start_bar,
                end_bar=end_bar,
                midi_start_sec=round(float(midi_start), 6),
                midi_end_sec=round(float(midi_end), 6),
                start_sec=round(float(midi_start * scale), 6),
                end_sec=round(float(min(audio_duration, midi_end * scale)), 6),
            )
        )
    for index in range(1, len(segments)):
        if segments[index].start_sec < segments[index - 1].end_sec:
            segments[index].start_sec = segments[index - 1].end_sec
    if segments:
        segments[0].start_sec = 0.0
        segments[-1].end_sec = round(audio_duration, 6)
    return segments, scale


def refine_long_segments(
    boundaries: Sequence[int],
    bars: Sequence[Tuple[float, float]],
    bar_features: Sequence[dict],
) -> List[int]:
    final_boundaries = [boundaries[0]]
    for start_bar, end_bar in zip(boundaries[:-1], boundaries[1:]):
        seg_bar_count = end_bar - start_bar
        seg_duration = bars[end_bar - 1][1] - bars[start_bar][0]
        if seg_bar_count < 8 or seg_duration < 24.0:
            final_boundaries.append(end_bar)
            continue

        local_features = bar_features[start_bar:end_bar]
        local_scores = compute_change_scores(local_features)
        repeat_split = find_adjacent_repeat_split(bar_features, start_bar, end_bar, local_scores)
        if repeat_split is not None:
            repeat_boundary, repeat_score = repeat_split
            if repeat_score >= 0.82:
                final_boundaries.extend([repeat_boundary, end_bar])
                continue

        if seg_bar_count < 14 or seg_duration < 34.0:
            final_boundaries.append(end_bar)
            continue

        target_subsegments = max(1, min(3, round(seg_duration / 30.0)))
        local_boundaries = select_boundaries_from_scores(
            local_scores,
            len(local_features),
            min_bars=3,
            target_segments=target_subsegments + 1,
            threshold_scale=0.38,
        )
        if len(local_boundaries) <= 2:
            final_boundaries.append(end_bar)
            continue
        for boundary in local_boundaries[1:]:
            absolute_boundary = start_bar + boundary
            if absolute_boundary > final_boundaries[-1]:
                final_boundaries.append(absolute_boundary)
    if final_boundaries[-1] != boundaries[-1]:
        final_boundaries.append(boundaries[-1])
    return sorted(set(final_boundaries))


def build_segments(
    bars: Sequence[Tuple[float, float]],
    bar_features: Sequence[dict],
    midi_duration: float,
    audio_duration: float,
) -> Tuple[List[Segment], dict]:
    bar_count = len(bars)
    if bar_count <= 1:
        return build_segments_basic(bars, bar_features, midi_duration, audio_duration)

    raw_change_scores = compute_change_scores(bar_features)
    ruptures_boundaries = get_ruptures_boundaries(bar_features, audio_duration)
    change_scores = build_boundary_support_scores(bar_features, raw_change_scores, ruptures_boundaries)
    target_segments = max(5, min(14, round(audio_duration / 28.0)))
    coarse_boundaries = select_boundaries_from_scores(
        change_scores,
        bar_count,
        min_bars=3,
        target_segments=target_segments,
        threshold_scale=0.34,
    )
    refined_boundaries = refine_long_segments(coarse_boundaries, bars, bar_features)
    refined_boundaries = insert_micro_boundaries(refined_boundaries, bars, bar_features)
    segments, scale = make_segments_from_boundaries(refined_boundaries, bars, midi_duration, audio_duration)
    return segments, {
        "time_scale": scale,
        "change_scores": [round(score, 6) for score in change_scores],
        "raw_change_scores": [round(score, 6) for score in raw_change_scores],
        "ruptures_boundaries": ruptures_boundaries,
        "coarse_boundaries": coarse_boundaries,
        "refined_boundaries": refined_boundaries,
    }


def merge_short_segments(segments: List[Segment], min_duration_sec: float = 8.0) -> List[Segment]:
    merged = list(segments)
    changed = True
    while changed and len(merged) > 1:
        changed = False
        for index, segment in enumerate(merged):
            duration = segment.end_sec - segment.start_sec
            if duration >= min_duration_sec:
                continue
            if index == 0:
                target = 1
            elif index == len(merged) - 1:
                target = index - 1
            else:
                left_gap = merged[index - 1].end_sec - merged[index - 1].start_sec
                right_gap = merged[index + 1].end_sec - merged[index + 1].start_sec
                target = index - 1 if left_gap >= right_gap else index + 1
            if target < index:
                merged[target].end_bar = segment.end_bar
                merged[target].midi_end_sec = segment.midi_end_sec
                merged[target].end_sec = segment.end_sec
            else:
                merged[target].start_bar = segment.start_bar
                merged[target].midi_start_sec = segment.midi_start_sec
                merged[target].start_sec = segment.start_sec
            del merged[index]
            changed = True
            break
    for index, segment in enumerate(merged):
        segment.index = index
    return merged


def density_bucket(value: float) -> str:
    if value < 2.0:
        return "sparse"
    if value < 5.0:
        return "medium"
    return "dense"


def energy_bucket(value: float) -> str:
    if value < 0.45:
        return "low"
    if value < 0.75:
        return "medium"
    return "high"


def register_label(pitch_value: Optional[float]) -> str:
    if pitch_value is None:
        return "mid"
    if pitch_value < 48:
        return "low"
    if pitch_value <= 83:
        return "mid"
    return "high"


def attach_role_attributes(
    segments: List[Segment],
    bar_features: Sequence[dict],
    stats: dict,
    pm: Optional[pretty_midi.PrettyMIDI] = None,
    bars: Optional[Sequence[Tuple[float, float]]] = None,
) -> None:
    if pm is not None and bars is not None:
        attach_exact_instrument_attributes(segments, pm, bars)
        return

    for segment in segments:
        bar_slice = bar_features[segment.start_bar : segment.end_bar]
        role_payload: List[dict] = []
        for role in ROLE_PRIORITY:
            onsets = sum(bar["role_features"][role]["onsets"] for bar in bar_slice)
            note_count = sum(bar["role_features"][role]["note_count"] for bar in bar_slice)
            if note_count == 0:
                continue
            active_ratio = float(np.mean([bar["role_features"][role]["active_ratio"] for bar in bar_slice]))
            pitch_values = [
                bar["role_features"][role]["pitch_median"]
                for bar in bar_slice
                if bar["role_features"][role]["pitch_median"] is not None
            ]
            velocity_values = [
                bar["role_features"][role]["velocity_mean"]
                for bar in bar_slice
                if bar["role_features"][role]["velocity_mean"] is not None
            ]
            segment_duration = max(segment.midi_end_sec - segment.midi_start_sec, 1e-6)
            density_score = onsets / segment_duration
            energy_score = (float(np.mean(velocity_values)) / 127.0) if velocity_values else 0.0
            role_payload.append(
                {
                    "name": role,
                    "density": density_bucket(density_score),
                    "register": register_label(float(np.median(pitch_values)) if pitch_values else None),
                    "energy_level": energy_bucket(energy_score),
                    "energy_score": round(energy_score, 4),
                    "active_ratio": round(active_ratio, 4),
                    "note_count": int(note_count),
                    "pitch_median": round(float(np.median(pitch_values)), 3) if pitch_values else None,
                }
            )
        role_payload = [
            item
            for item in role_payload
            if item["active_ratio"] >= 0.04 or item["note_count"] >= 8
        ]
        role_payload.sort(
            key=lambda item: (-item["active_ratio"], -item["note_count"], ROLE_PRIORITY.index(item["name"]))
        )
        segment.roles = role_payload


def attach_exact_instrument_attributes(
    segments: List[Segment],
    pm: pretty_midi.PrettyMIDI,
    bars: Sequence[Tuple[float, float]],
) -> None:
    for segment in segments:
        local_bars = bars[segment.start_bar : segment.end_bar]
        grouped: Dict[str, dict] = {}
        for instrument in pm.instruments:
            label = exact_instrument_label(instrument)
            bar_infos = instrument_signature_for_bars(instrument, local_bars)
            active_infos = [info for info in bar_infos if info["active"]]
            if not active_infos:
                continue
            segment_notes = [
                note
                for note in instrument.notes
                if not (note.end <= segment.midi_start_sec or note.start >= segment.midi_end_sec)
            ]
            onset_groups: Dict[float, int] = {}
            for note in segment_notes:
                if segment.midi_start_sec <= note.start < segment.midi_end_sec:
                    onset_key = round(float(note.start), 3)
                    onset_groups[onset_key] = onset_groups.get(onset_key, 0) + 1
            active_ratios = [info["active_ratio"] for info in bar_infos]
            onsets = sum(info["onsets"] for info in active_infos)
            note_count = sum(info["note_count"] for info in active_infos)
            pitch_values = [pitch for info in active_infos for pitch in info["pitch_values"]]
            duration_values = [
                overlap_duration(note.start, note.end, segment.midi_start_sec, segment.midi_end_sec)
                for note in segment_notes
            ]
            energy_scores = [info["energy_score"] for info in active_infos if info["energy_score"] > 0.0]
            segment_duration = max(segment.midi_end_sec - segment.midi_start_sec, 1e-6)
            density_score = onsets / segment_duration
            payload = grouped.setdefault(
                label,
                {
                    "name": label,
                    "instrument_role": classify_role(instrument),
                    "program": int(instrument.program),
                    "program_name": "drum kit" if instrument.is_drum else midi_program_name(instrument.program),
                    "is_drum": bool(instrument.is_drum),
                    "density_score_total": 0.0,
                    "energy_values": [],
                    "active_ratio_values": [],
                    "note_count": 0,
                    "pitch_values": [],
                    "duration_values": [],
                    "polyphony_values": [],
                },
            )
            payload["density_score_total"] += density_score
            payload["energy_values"].extend(energy_scores)
            payload["active_ratio_values"].append(float(np.mean(active_ratios)))
            payload["note_count"] += int(note_count)
            payload["pitch_values"].extend(pitch_values)
            payload["duration_values"].extend(duration_values)
            payload["polyphony_values"].extend(onset_groups.values())

        role_payload: List[dict] = []
        for payload in grouped.values():
            pitch_values = payload.pop("pitch_values")
            duration_values = payload.pop("duration_values")
            polyphony_values = payload.pop("polyphony_values")
            energy_values = payload.pop("energy_values")
            active_ratio_values = payload.pop("active_ratio_values")
            density_score = payload.pop("density_score_total")
            energy_score = float(np.mean(energy_values)) if energy_values else 0.0
            active_ratio = float(np.mean(active_ratio_values)) if active_ratio_values else 0.0
            role = str(payload.get("instrument_role") or "other")
            role_payload.append(
                {
                    **payload,
                    "density": density_bucket(density_score),
                    "register": register_label(float(np.median(pitch_values)) if pitch_values else None),
                    "energy_level": energy_bucket(energy_score),
                    "energy_score": round(energy_score, 4),
                    "active_ratio": round(active_ratio, 4),
                    "density_score": round(float(density_score), 4),
                    "pitch_median": round(float(np.median(pitch_values)), 3) if pitch_values else None,
                    "pitch_range": int(max(pitch_values) - min(pitch_values)) if pitch_values else 0,
                    "avg_note_duration_sec": round(float(np.mean(duration_values)), 4) if duration_values else 0.0,
                    "polyphony_mean": round(float(np.mean(polyphony_values)), 4) if polyphony_values else 1.0,
                    "pattern_type": infer_pattern_type(role, density_score, active_ratio, pitch_values),
                }
            )
        role_payload = [
            item
            for item in role_payload
            if item["active_ratio"] >= 0.04 or item["note_count"] >= 8
        ]
        role_payload.sort(
            key=lambda item: (-item["active_ratio"], -item["note_count"], item["name"])
        )
        segment.roles = role_payload


def segment_duration(segment: Segment) -> float:
    return segment.end_sec - segment.start_sec


def build_segment_similarity_matrix(signatures: Sequence[np.ndarray]) -> List[List[float]]:
    matrix: List[List[float]] = []
    for left in signatures:
        row = []
        for right in signatures:
            row.append(cosine_similarity(left, right))
        matrix.append(row)
    return matrix


def cluster_segment_families(
    segments: Sequence[Segment], signatures: Sequence[np.ndarray], similarity_matrix: Sequence[Sequence[float]]
) -> List[dict]:
    family_similarity_threshold = 0.965
    families: List[dict] = []
    assignments: List[int] = []
    for index, signature in enumerate(signatures):
        best_family = None
        best_similarity = -1.0
        for family_id, family in enumerate(families):
            similarity = cosine_similarity(signature, family["prototype"])
            if similarity > best_similarity:
                best_similarity = similarity
                best_family = family_id
        if best_family is not None and best_similarity >= family_similarity_threshold:
            family = families[best_family]
            family["member_indices"].append(index)
            member_sigs = [signatures[item] for item in family["member_indices"]]
            family["prototype"] = np.mean(np.stack(member_sigs), axis=0)
            assignments.append(best_family)
        else:
            families.append({"family_id": f"fam_{len(families)}", "member_indices": [index], "prototype": signature})
            assignments.append(len(families) - 1)

    for family in families:
        members = family["member_indices"]
        family["count"] = len(members)
        family["positions"] = members
        family["is_repeated"] = len(members) >= 2
        family["non_adjacent_repeat"] = any(
            abs(members[right] - members[left]) > 1 for left in range(len(members)) for right in range(left + 1, len(members))
        )
        family["average_energy"] = safe_mean([float(signatures[item][1]) for item in members], 0.0)
        family["average_density"] = safe_mean([float(signatures[item][0]) for item in members], 0.0)
        family["coverage"] = members[-1] - members[0] if len(members) > 1 else 0
    return [{"assignments": assignments}, *families]


def describe_texture(segment: Segment) -> str:
    roles = segment.roles or []
    role_names = texture_role_names(roles)
    if {"lead", "pad"} <= role_names:
        return "layered_lead_pad"
    if "drums" in role_names and "bass" in role_names:
        return "rhythm_driven"
    if "pad" in role_names:
        return "sustained_pad"
    if "lead" in role_names:
        return "melodic_front"
    return "sparse_arrangement"


def describe_arrangement_change(index: int, signatures: Sequence[np.ndarray]) -> str:
    if index == 0:
        return "entry"
    similarity = cosine_similarity(signatures[index - 1], signatures[index])
    if similarity >= 0.97:
        return "continuation"
    if similarity >= 0.88:
        return "variation"
    return "contrast"


def assign_segment_labels(segments: List[Segment], bar_features: Sequence[dict]) -> dict:
    if not segments:
        return {"families": [], "section_relations": [], "subsection_relations": []}

    signatures = [segment_signature(bar_features[segment.start_bar : segment.end_bar]) for segment in segments]
    similarity_matrix = build_segment_similarity_matrix(signatures)
    family_bundle = cluster_segment_families(segments, signatures, similarity_matrix)
    assignments = family_bundle[0]["assignments"]
    families = family_bundle[1:]
    family_lookup = {index: families[family_idx] for index, family_idx in enumerate(assignments)}

    repeated_candidates = [
        family for family in families if family["is_repeated"] and family["count"] < max(2, len(segments) - 1)
    ]
    chorus_family = None
    if repeated_candidates:
        chorus_family = max(
            repeated_candidates,
            key=lambda family: (
                family["count"] * 0.45
                + family["average_energy"] * 0.35
                + family["coverage"] * 0.1
                + (0.15 if family["non_adjacent_repeat"] else 0.0)
            ),
        )
    verse_family = None
    if repeated_candidates:
        remaining = [family for family in repeated_candidates if chorus_family is None or family["family_id"] != chorus_family["family_id"]]
        if remaining:
            verse_family = max(
                remaining,
                key=lambda family: (
                    family["count"] * 0.45
                    + family["average_density"] * 0.2
                    - family["average_energy"] * 0.1
                    + (0.1 if family["non_adjacent_repeat"] else 0.0)
                ),
            )

    median_energy = statistics.median(float(signature[1]) for signature in signatures)
    median_density = statistics.median(float(signature[0]) for signature in signatures)
    section_relations: List[dict] = []
    subsection_relations: List[dict] = []

    for family in families:
        member_ids = [f"seg_{segments[index].index}" for index in family["member_indices"]]
        if family["is_repeated"] and family["non_adjacent_repeat"] and family["count"] <= max(2, len(segments) - 1):
            similarities = [
                similarity_matrix[left][right]
                for left in family["member_indices"]
                for right in family["member_indices"]
                if left < right and abs(left - right) > 1
            ]
            similarity = safe_mean(similarities, 0.0)
            variant_degree = "low" if similarity >= 0.97 else "medium" if similarity >= 0.92 else "high"
            section_relations.append(
                {
                    "relation_id": f"section_repeat_{family['family_id']}",
                    "type": "section_repeat",
                    "segment_ids": member_ids,
                    "family_id": family["family_id"],
                    "similarity": round(similarity, 4),
                    "variant_degree": variant_degree,
                }
            )

    for index, segment in enumerate(segments):
        family = family_lookup[index]
        segment.family_id = family["family_id"]
        segment.repeat_neighbors = [
            f"seg_{segments[other].index}"
            for other in family["member_indices"]
            if other != index and similarity_matrix[index][other] >= 0.9
        ]
        repetition_profile = "unique"
        if family["is_repeated"]:
            repetition_profile = "non_adjacent_repeat" if family["non_adjacent_repeat"] else "adjacent_repeat"
        segment.descriptive_profile = {
            "energy_band": energy_bucket(float(signatures[index][1])),
            "density_band": density_bucket(float(signatures[index][0])),
            "texture_profile": describe_texture(segment),
            "repetition_profile": repetition_profile,
            "arrangement_change": describe_arrangement_change(index, signatures),
        }
        segment.structural_profile = {
            "signature_energy": round(float(signatures[index][1]), 4),
            "signature_density": round(float(signatures[index][0]), 4),
            "active_roles": round(float(signatures[index][3] * 6.0), 3),
        }

        if index == 0:
            segment.label = "intro"
            segment.label_confidence = 0.92
            segment.family_role = "intro_anchor"
            continue
        if index == len(segments) - 1 and len(segments) > 1:
            segment.label = "outro"
            segment.label_confidence = 0.9
            segment.family_role = "outro_anchor"
            continue

        duration = segment_duration(segment)
        energy = float(signatures[index][1])
        density = float(signatures[index][0])
        family_role = "unique"
        if chorus_family and family["family_id"] == chorus_family["family_id"]:
            segment.label = "chorus"
            segment.label_confidence = 0.78
            family_role = "primary_repeat"
        elif verse_family and family["family_id"] == verse_family["family_id"]:
            segment.label = "verse"
            segment.label_confidence = 0.72
            family_role = "secondary_repeat"
        elif repetition_profile == "adjacent_repeat":
            segment.label = "transition" if duration < 14.0 else "instrumental"
            segment.label_confidence = 0.6
            family_role = "adjacent_variant"
        elif duration < 10.0:
            segment.label = "transition" if energy >= median_energy else "break"
            segment.label_confidence = 0.58
        elif density < median_density * 0.82 and energy < median_energy * 0.92:
            segment.label = "break"
            segment.label_confidence = 0.62
        elif index > 0 and index < len(segments) - 1 and energy >= median_energy and repetition_profile == "unique":
            segment.label = "bridge"
            segment.label_confidence = 0.64
        else:
            segment.label = "instrumental" if len(segment.roles or []) <= 2 else "verse"
            segment.label_confidence = 0.61 if segment.label == "instrumental" else 0.66
        segment.family_role = family_role

    for index in range(len(segments) - 1):
        similarity = similarity_matrix[index][index + 1]
        left_duration = segment_duration(segments[index])
        right_duration = segment_duration(segments[index + 1])
        duration_ratio = min(left_duration, right_duration) / max(left_duration, right_duration)
        if similarity < 0.985 or duration_ratio < 0.65:
            continue
        variant_degree = "low" if similarity >= 0.98 else "medium"
        subsection_relations.append(
            {
                "relation_id": f"adjacent_repeat_seg_{segments[index].index}_seg_{segments[index + 1].index}",
                "type": "adjacent_subsection_repeat",
                "parent_segment_id": f"seg_{segments[index].index}",
                "left_segment_id": f"seg_{segments[index].index}",
                "right_segment_id": f"seg_{segments[index + 1].index}",
                "similarity": round(similarity, 4),
                "variant_degree": variant_degree,
            }
        )
    family_summaries = [
        {
            "family_id": family["family_id"],
            "segment_ids": [f"seg_{segments[index].index}" for index in family["member_indices"]],
            "count": family["count"],
            "non_adjacent_repeat": family["non_adjacent_repeat"],
            "average_energy": round(family["average_energy"], 4),
            "average_density": round(family["average_density"], 4),
            "coverage": family["coverage"],
        }
        for family in families
    ]
    return {
        "families": family_summaries,
        "section_relations": section_relations,
        "subsection_relations": subsection_relations,
    }


def dominant_roles(segment: Segment, limit: int = 3) -> List[dict]:
    roles = segment.roles or []
    return roles[:limit]


def infer_pattern_type(role: str, density_score: float, active_ratio: float, pitch_values: Sequence[int]) -> str:
    pitch_range = (max(pitch_values) - min(pitch_values)) if pitch_values else 0
    if role == "pad" or active_ratio >= 0.72 and density_score < 2.0:
        return "sustained_pad"
    if role == "drums" and density_score < 2.5:
        return "accent_hits"
    if density_score >= 4.5 and pitch_range <= 5:
        return "ostinato"
    if density_score >= 2.2 and pitch_range > 7:
        return "arpeggio"
    if active_ratio < 0.2:
        return "accent_hits"
    if pitch_range <= 4:
        return "chord_stab"
    return "melodic_phrase"


def activity_bucket(active_ratio: float) -> str:
    if active_ratio < 0.2:
        return "sporadic"
    if active_ratio < 0.55:
        return "intermittent"
    return "continuous"


def instrument_signature_for_bars(instrument: pretty_midi.Instrument, bars: Sequence[Tuple[float, float]]) -> List[dict]:
    output: List[dict] = []
    for start, end in bars:
        duration = max(end - start, 1e-6)
        notes = [note for note in instrument.notes if not (note.end <= start or note.start >= end)]
        onsets = [note for note in notes if start <= note.start < end]
        velocities = [note.velocity for note in notes]
        pitches = [note.pitch for note in notes]
        active_duration = sum(overlap_duration(note.start, note.end, start, end) for note in notes)
        output.append(
            {
                "active": bool(notes),
                "onsets": len(onsets),
                "note_count": len(notes),
                "active_ratio": min(active_duration / duration, 1.0),
                "density_score": len(onsets) / duration,
                "energy_score": (float(np.mean(velocities)) / 127.0) if velocities else 0.0,
                "pitch_median": float(np.median(pitches)) if pitches else None,
                "pitch_values": pitches,
            }
        )
    return output


def instrument_bar_vector(bar_info: dict) -> np.ndarray:
    pitch_value = (bar_info["pitch_median"] or 60.0) / 127.0
    return np.array(
        [bar_info["active_ratio"], bar_info["density_score"], bar_info["energy_score"], pitch_value],
        dtype=float,
    )


def split_instrument_spans(bar_infos: Sequence[dict]) -> List[Tuple[int, int]]:
    active_indices = [index for index, info in enumerate(bar_infos) if info["active"]]
    groups = contiguous_groups(active_indices)
    spans: List[Tuple[int, int]] = []
    for start, end in groups:
        current_start = start
        prev_vector = instrument_bar_vector(bar_infos[start])
        for index in range(start + 1, end):
            current = bar_infos[index]
            prev = bar_infos[index - 1]
            current_vector = instrument_bar_vector(current)
            similarity = cosine_similarity(prev_vector, current_vector)
            large_shift = (
                abs(current["density_score"] - prev["density_score"]) > 1.6
                or abs(current["active_ratio"] - prev["active_ratio"]) > 0.35
                or abs((current["pitch_median"] or 60.0) - (prev["pitch_median"] or 60.0)) > 7.0
            )
            if similarity < 0.84 or large_shift:
                spans.append((current_start, index))
                current_start = index
            prev_vector = current_vector
        spans.append((current_start, end))
    return spans


def describe_instrument_span(
    role: str,
    instrument_name: str,
    pattern_type: str,
    start_bar_local: int,
    end_bar_local: int,
    variation_from_previous: str,
    repeat_within_segment: str,
) -> str:
    bar_text = (
        f"bars {start_bar_local + 1}-{end_bar_local}"
        if end_bar_local - start_bar_local > 1
        else f"bar {start_bar_local + 1}"
    )
    variation_text = {
        "same": "continuing the same figure as the previous phrase",
        "varied": "returning with a mild variation",
        "contrasted": "shifting to a contrasted figure",
        "re_entry": "re-entering after a brief gap",
        "opening": "establishing the opening figure",
    }.get(variation_from_previous, "continuing the arrangement")
    repeat_text = {
        "direct_repeat": "It directly repeats a neighboring phrase.",
        "varied_repeat": "It echoes a neighboring phrase with a small variation.",
        "none": "",
    }[repeat_within_segment]
    return (
        f"{instrument_name} ({role}) is active in {bar_text} as a {pattern_type.replace('_', ' ')} phrase, "
        f"{variation_text}. {repeat_text}".strip()
    )


def build_instrument_spans(
    pm: pretty_midi.PrettyMIDI, segment: Segment, bars: Sequence[Tuple[float, float]]
) -> List[dict]:
    local_bars = bars[segment.start_bar : segment.end_bar]
    spans: List[dict] = []
    segment_scale = segment_duration(segment) / max(segment.midi_end_sec - segment.midi_start_sec, 1e-6)
    for instrument_id, instrument in enumerate(pm.instruments):
        role = classify_role(instrument)
        instrument_name = exact_instrument_label(instrument)
        bar_infos = instrument_signature_for_bars(instrument, local_bars)
        split_points = split_instrument_spans(bar_infos)
        if not split_points:
            continue
        previous_vector = None
        previous_end = None
        previous_span_vector = None
        for span_index, (start_local, end_local) in enumerate(split_points):
            slice_infos = bar_infos[start_local:end_local]
            start_sec = local_bars[start_local][0]
            end_sec = local_bars[end_local - 1][1]
            active_ratios = [item["active_ratio"] for item in slice_infos]
            density_scores = [item["density_score"] for item in slice_infos]
            energy_scores = [item["energy_score"] for item in slice_infos]
            pitch_values = [pitch for item in slice_infos for pitch in item["pitch_values"]]
            span_vector = np.mean(np.stack([instrument_bar_vector(item) for item in slice_infos]), axis=0)
            if previous_vector is None:
                variation = "opening"
            elif previous_end is not None and start_local > previous_end:
                variation = "re_entry"
            else:
                similarity = cosine_similarity(previous_vector, span_vector)
                variation = "same" if similarity >= 0.96 else "varied" if similarity >= 0.86 else "contrasted"
            repeat_within_segment = "none"
            if previous_span_vector is not None:
                similarity = cosine_similarity(previous_span_vector, span_vector)
                if similarity >= 0.97:
                    repeat_within_segment = "direct_repeat"
                elif similarity >= 0.9:
                    repeat_within_segment = "varied_repeat"
            pattern_type = infer_pattern_type(
                role,
                safe_mean(density_scores, 0.0),
                safe_mean(active_ratios, 0.0),
                pitch_values,
            )
            spans.append(
                {
                    "span_id": f"inst_{instrument_id}_span_{span_index}",
                    "instrument_id": instrument_id,
                    "instrument_name": instrument_name,
                    "program": int(instrument.program),
                    "program_name": "drum kit" if instrument.is_drum else midi_program_name(instrument.program),
                    "is_drum": bool(instrument.is_drum),
                    "role": role,
                    "start_bar_local": start_local,
                    "end_bar_local": end_local,
                    "start_sec": round(segment.start_sec + (start_sec - segment.midi_start_sec) * segment_scale, 6),
                    "end_sec": round(segment.start_sec + (end_sec - segment.midi_start_sec) * segment_scale, 6),
                    "pattern_type": pattern_type,
                    "activity_level": activity_bucket(safe_mean(active_ratios, 0.0)),
                    "register": register_label(float(np.median(pitch_values)) if pitch_values else None),
                    "density": density_bucket(safe_mean(density_scores, 0.0)),
                    "energy_level": energy_bucket(safe_mean(energy_scores, 0.0)),
                    "variation_from_previous": variation,
                    "repeat_within_segment": repeat_within_segment,
                    "description_template": describe_instrument_span(
                        role,
                        instrument_name,
                        pattern_type,
                        start_local,
                        end_local,
                        variation,
                        repeat_within_segment,
                    ),
                    "description_qwen": None,
                }
            )
            previous_vector = span_vector
            previous_span_vector = span_vector
            previous_end = end_local
    spans.sort(key=lambda item: (item["start_bar_local"], item["instrument_id"], item["span_id"]))
    return spans


def build_description_template(segment: Segment, bpm_hint: float) -> str:
    roles = dominant_roles(segment)
    role_bits = []
    for role in roles:
        role_bits.append(f"{role['density']} {role['register']}-register {role['name']}")
    if not role_bits:
        role_text = "a lightly active arrangement"
    elif len(role_bits) == 1:
        role_text = role_bits[0]
    elif len(role_bits) == 2:
        role_text = f"{role_bits[0]} and {role_bits[1]}"
    else:
        role_text = f"{role_bits[0]}, {role_bits[1]}, and {role_bits[2]}"
    overall_energy = "medium"
    overall_density = "medium"
    if roles:
        energy_levels = [role["energy_level"] for role in roles]
        density_levels = [role["density"] for role in roles]
        if "high" in energy_levels:
            overall_energy = "high"
        elif all(level == "low" for level in energy_levels):
            overall_energy = "low"
        if "dense" in density_levels:
            overall_density = "dense"
        elif all(level == "sparse" for level in density_levels):
            overall_density = "sparse"
    tempo_feel = "medium-tempo"
    if bpm_hint < 85:
        tempo_feel = "slow-tempo"
    elif bpm_hint > 135:
        tempo_feel = "fast-tempo"
    label_name = segment.label.replace("_", " ")
    return (
        f"{label_name.capitalize()} segment with {role_text}, "
        f"{overall_density} overall density, {overall_energy} energy, and a {tempo_feel} feel."
    )


def qwen_enabled(args: argparse.Namespace) -> bool:
    return args.qwen and bool(os.getenv("DASHSCOPE_API_KEY"))


def encode_audio_as_data_url(audio_path: Path) -> str:
    base64_audio = base64.b64encode(audio_path.read_bytes()).decode("utf-8")
    return f"data:audio/wav;base64,{base64_audio}"


def extract_message_text(response_json: dict) -> str:
    choices = response_json.get("choices") or []
    if not choices:
        raise ValueError("Missing choices in Qwen response")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if text:
                    chunks.append(text)
        return "\n".join(chunk.strip() for chunk in chunks if chunk.strip()).strip()
    raise ValueError("Unsupported Qwen response content")


def build_qwen_prompt(segment: Segment, bpm_hint: float, description_template: str) -> str:
    roles = dominant_roles(segment)
    role_facts = "; ".join(
        f"{role['name']} density={role['density']} register={role['register']} energy={role['energy_level']} active_ratio={role['active_ratio']}"
        for role in roles
    ) or "no dominant roles available"
    return textwrap.dedent(
        f"""
        You are describing a music segment for a structure-aware music dataset.
        Listen to the audio and write a concise English description in 2-4 sentences.

        Known structural facts:
        - section_label: {segment.label}
        - tempo_bpm: {bpm_hint:.2f}
        - dominant_roles: {role_facts}
        - fallback_template: {description_template}

        Constraints:
        - Focus on audible instrumentation, density, register, energy, texture, and arrangement.
        - Do not change the section label.
        - Do not invent detailed music theory, narrative meaning, or unsupported emotions.
        - Stay consistent with the provided structural facts when the audio allows.
        """
    ).strip()


def call_qwen_caption(
    audio_path: Path,
    prompt: str,
    base_url: str,
    model: str,
) -> dict:
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY is not configured")

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": encode_audio_as_data_url(audio_path),
                            "format": "wav",
                        },
                    },
                ],
            }
        ],
    }

    request = urllib.request.Request(
        url=base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


def description_conflicts(description: str, segment: Segment) -> bool:
    lowered = description.lower()
    role_names = {role["name"] for role in (segment.roles or [])}
    role_activity = {role["name"]: role["active_ratio"] for role in (segment.roles or [])}

    for role, keywords in ROLE_KEYWORDS.items():
        if role not in role_names or role_activity.get(role, 0.0) < 0.15:
            if any(keyword in lowered for keyword in keywords):
                if role == "drums":
                    return True
                if role == "bass" and ("bassline" in lowered or "sub-bass" in lowered):
                    return True

    densities = {role["density"] for role in (segment.roles or [])}
    if "sparse" in densities and ("dense" in lowered or "heavily layered" in lowered or "busy arrangement" in lowered):
        if "dense" not in densities:
            return True

    high_energy_present = any(role["energy_level"] == "high" for role in (segment.roles or []))
    if not high_energy_present and ("high-energy" in lowered or "intense" in lowered or "explosive" in lowered):
        return True
    return False


def read_wav_segment(wav_path: Path, start_sec: float, end_sec: float) -> Tuple[int, np.ndarray]:
    sample_rate, data = wavfile.read(str(wav_path))
    start_index = max(0, int(math.floor(start_sec * sample_rate)))
    end_index = min(len(data), int(math.ceil(end_sec * sample_rate)))
    return sample_rate, np.asarray(data[start_index:end_index])


def export_segment_audio(
    wav_path: Path, destination: Path, start_sec: float, end_sec: float, force: bool
) -> None:
    if destination.exists() and not force:
        return
    sample_rate, segment = read_wav_segment(wav_path, start_sec, end_sec)
    if segment.size == 0:
        raise ValueError(f"Empty audio segment from {wav_path} [{start_sec}, {end_sec}]")
    if segment.ndim > 1:
        segment = segment.mean(axis=1)
    segment = np.asarray(segment)
    if segment.dtype != np.float32:
        if np.issubdtype(segment.dtype, np.integer):
            segment = segment.astype(np.float32) / np.iinfo(segment.dtype).max
        else:
            segment = segment.astype(np.float32)
    target_sr = 16000
    if sample_rate != target_sr:
        gcd = math.gcd(sample_rate, target_sr)
        segment = resample_poly(segment, target_sr // gcd, sample_rate // gcd).astype(np.float32)
        sample_rate = target_sr
    peak = float(np.max(np.abs(segment))) if segment.size else 0.0
    if peak > 1.0:
        segment = segment / peak
    segment_int16 = np.clip(segment * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(str(destination), sample_rate, segment_int16)


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_qc_report(path: Path, song_row: dict) -> None:
    segments = song_row["segments"]
    durations = [segment["end_sec"] - segment["start_sec"] for segment in segments]
    status_counts: Dict[str, int] = {}
    for segment in segments:
        status = segment["description_status"]
        status_counts[status] = status_counts.get(status, 0) + 1
    lines = [
        f"# QC Report: {song_row['id']}",
        "",
        f"- MIDI: {song_row['midi_path']}",
        f"- WAV: {song_row['wav_path']}",
        f"- Audio duration: {song_row['duration_sec']:.3f}s",
        f"- Time signature: {song_row['time_signature']}",
        f"- Segment count: {len(segments)}",
        f"- Average segment length: {statistics.mean(durations):.3f}s",
        f"- Short segments (<6s): {sum(duration < 6.0 for duration in durations)}",
        f"- Description status counts: {json.dumps(status_counts, ensure_ascii=False)}",
        "",
        "## Segments",
        "",
    ]
    for segment in segments:
        lines.append(
            f"- {segment['segment_id']}: {segment['label']} "
            f"[{segment['start_sec']:.3f}, {segment['end_sec']:.3f}] "
            f"status={segment['description_status']} roles="
            f"{', '.join(role['name'] for role in segment['roles']) or 'none'} "
            f"family={segment.get('family_id', 'none')} spans={len(segment.get('instrument_spans', []))}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_song_row(
    pair: PairItem,
    pm: pretty_midi.PrettyMIDI,
    wav_info: dict,
    bars: Sequence[Tuple[float, float]],
    segments: List[Segment],
    relations: dict,
    tempo_map: List[dict],
    time_signature: str,
    genre: str,
    key_signature: str,
    artifact_dirs: Dict[str, Path],
    args: argparse.Namespace,
) -> dict:
    tempo_bpms = [item["bpm"] for item in tempo_map]
    bpm_hint = statistics.mean(tempo_bpms) if tempo_bpms else 120.0
    qwen_ok_budget = args.qwen_max_segments
    qwen_on = qwen_enabled(args)

    song_audio_dir = artifact_dirs["segment_audio"] / pair.pair_id
    if not args.skip_segment_audio:
        song_audio_dir.mkdir(parents=True, exist_ok=True)
    if args.force and not args.skip_segment_audio:
        for existing_clip in song_audio_dir.glob("seg_*.wav"):
            existing_clip.unlink()

    segment_rows = []
    for segment in segments:
        clip_path = song_audio_dir / f"seg_{segment.index:03d}.wav"
        if not args.skip_segment_audio:
            export_segment_audio(pair.wav_path, clip_path, segment.start_sec, segment.end_sec, args.force)
        segment.instrument_spans = build_instrument_spans(pm, segment, bars)
        description_template = build_description_template(segment, bpm_hint)
        description_qwen = None
        description_final = description_template
        description_status = "template_only"
        if qwen_on and qwen_ok_budget > 0:
            prompt = build_qwen_prompt(segment, bpm_hint, description_template)
            try:
                response_json = call_qwen_caption(clip_path, prompt, args.qwen_base_url, args.qwen_model)
                description_qwen = extract_message_text(response_json)
                if description_qwen and not description_conflicts(description_qwen, segment):
                    description_final = description_qwen
                    description_status = "qwen_ok"
                    qwen_ok_budget -= 1
                else:
                    description_status = "qwen_conflict_fallback"
            except (RuntimeError, ValueError, urllib.error.URLError, urllib.error.HTTPError) as exc:
                description_qwen = f"Qwen call failed: {exc}"
                description_status = "qwen_error_fallback"
        segment_rows.append(
            {
                "segment_id": f"seg_{segment.index}",
                "start_sec": round(segment.start_sec, 6),
                "end_sec": round(segment.end_sec, 6),
                "midi_start_sec": round(segment.midi_start_sec, 6),
                "midi_end_sec": round(segment.midi_end_sec, 6),
                "start_bar": segment.start_bar,
                "end_bar": segment.end_bar,
                "label": segment.label,
                "label_confidence": round(segment.label_confidence, 4),
                "family_id": segment.family_id,
                "family_role": segment.family_role,
                "repeat_neighbors": segment.repeat_neighbors or [],
                "descriptive_profile": segment.descriptive_profile or {},
                "structural_profile": segment.structural_profile or {},
                "label_candidate_qwen": segment.label_candidate_qwen,
                "label_rationale_qwen": segment.label_rationale_qwen,
                "description_template": description_template,
                "description_qwen": description_qwen,
                "description_final": description_final,
                "description_status": description_status,
                "roles": segment.roles or [],
                "instrument_spans": segment.instrument_spans or [],
                "audio_clip_path": None if args.skip_segment_audio else str(clip_path.resolve()),
            }
        )

    midi_duration = float(pm.get_end_time())
    audio_duration = float(wav_info["duration_sec"])
    duration_delta = audio_duration - midi_duration
    short_segments = sum((item["end_sec"] - item["start_sec"]) < 6.0 for item in segment_rows)
    other_segments = sum(
        1 for item in segment_rows if item["roles"] and item["roles"][0]["name"] == "other"
    )
    status_counts: Dict[str, int] = {}
    for item in segment_rows:
        status_counts[item["description_status"]] = status_counts.get(item["description_status"], 0) + 1

    return {
        "id": pair.pair_id,
        "source": "FreeMIDI+wav_real",
        "midi_path": str(pair.midi_path.resolve()),
        "wav_path": str(pair.wav_path.resolve()),
        "duration_sec": round(audio_duration, 6),
        "midi_duration_sec": round(midi_duration, 6),
        "tempo_map": tempo_map,
        "time_signature": time_signature,
        "genre": genre,
        "key_signature": key_signature,
        "segments": segment_rows,
        "relations": relations,
        "qc": {
            "duration_alignment_ok": abs(duration_delta) <= max(10.0, midi_duration * 0.05),
            "duration_delta_sec": round(duration_delta, 6),
            "segment_source": "musiclayout",
            "manual_reviewed": False,
            "too_short_segment_count": short_segments,
            "segment_count": len(segment_rows),
            "other_lead_segment_count": other_segments,
            "section_repeat_count": len(relations.get("section_relations", [])),
            "subsection_repeat_count": len(relations.get("subsection_relations", [])),
            "description_status_counts": status_counts,
        },
    }


def main() -> int:
    args = parse_args()
    midi_dir = Path(args.midi_dir)
    wav_dir = Path(args.wav_dir)
    output_root = Path(args.output_root)
    artifact_dirs = ensure_dirs(output_root)

    song_filter = args.song_filter
    if args.selection_manifest:
        selected_stems = []
        for line in args.selection_manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                selected_stems.append(Path(json.loads(line)["path"]).stem)
        if song_filter:
            selected_stems = sorted(set(selected_stems) & set(song_filter))
        song_filter = selected_stems
    pairs = scan_pairs(midi_dir, wav_dir, song_filter)
    if args.limit is not None:
        pairs = pairs[: args.limit]
    if not pairs:
        print("No MIDI/WAV pairs found.", file=sys.stderr)
        return 1

    manifest_rows = []
    song_rows = []

    for pair in pairs:
        pm = pretty_midi.PrettyMIDI(str(pair.midi_path))
        wav_info = read_wav_info(pair.wav_path)
        midi_duration = float(pm.get_end_time())
        audio_duration = float(wav_info["duration_sec"])
        duration_delta = audio_duration - midi_duration
        alignment_ok = abs(duration_delta) <= max(10.0, midi_duration * 0.05)
        manifest_rows.append(
            {
                "pair_id": pair.pair_id,
                "midi_path": str(pair.midi_path.resolve()),
                "wav_path": str(pair.wav_path.resolve()),
                "source": "FreeMIDI+wav_real",
                "duration_midi_sec": round(midi_duration, 6),
                "duration_wav_sec": round(audio_duration, 6),
                "duration_delta_sec": round(duration_delta, 6),
                "alignment_status": "ok" if alignment_ok else "warning",
            }
        )

        bars = get_downbeat_bars(pm)
        beat_times = get_beats_with_end(pm)
        bar_features, stats = collect_bar_features(pm, bars)
        segments, segment_debug = build_segments(
            bars, bar_features, midi_duration, audio_duration
        )
        segments = merge_short_segments(segments)
        segments = refine_segment_boundaries_with_beats(
            segments,
            pm,
            bars,
            bar_features,
            beat_times,
            audio_duration,
        )
        attach_role_attributes(segments, bar_features, stats, pm=pm, bars=bars)
        relations = assign_segment_labels(segments, bar_features)

        tempo_map = get_tempo_map(pm)
        time_signature = get_time_signature(pm)
        genre = get_genre_from_midi_path(str(pair.midi_path))
        key_signature = get_key_signature(pm)
        song_row = build_song_row(
            pair,
            pm,
            wav_info,
            bars,
            segments,
            relations,
            tempo_map,
            time_signature,
            genre,
            key_signature,
            artifact_dirs,
            args,
        )
        song_row["qc"]["time_scale"] = round(segment_debug["time_scale"], 6)
        song_row["qc"]["change_scores"] = segment_debug["change_scores"]
        song_row["musiclayout_text"] = serialize_song(song_row)
        song_rows.append(song_row)

        per_song_json = artifact_dirs["layout_jsonl"] / f"{pair.pair_id}.layout.json"
        per_song_json.write_text(json.dumps(song_row, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        write_qc_report(artifact_dirs["qc_reports"] / f"{pair.pair_id}.md", song_row)

    write_jsonl(output_root / "pairs_manifest.jsonl", manifest_rows)
    write_jsonl(artifact_dirs["layout_jsonl"] / "songs.jsonl", song_rows)

    print(f"Processed {len(song_rows)} songs")
    print(f"Manifest: {(output_root / 'pairs_manifest.jsonl').resolve()}")
    print(f"Song JSONL: {(artifact_dirs['layout_jsonl'] / 'songs.jsonl').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
