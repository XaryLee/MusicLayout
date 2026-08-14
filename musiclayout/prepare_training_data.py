"""
Build training JSONL from songs.jsonl layouts + extracted 5Hz audio codes.

Combines:
  - Song layout metadata from songs.jsonl (plan text, caption, structural info)
  - Extracted 5Hz audio codes from extract_audio_codes.py output
  - CoT metadata (bpm, duration, keyscale, time_signature)

Output: data/acestep_training_full.jsonl

Usage:
    python -m musiclayout.prepare_training_data \
        --songs-jsonl data/layout_source/layout_jsonl/songs_captioned.jsonl \
        --codes-dir data/audio_codes_5hz \
        --output data/acestep_training_full.jsonl

Paper correspondence — ``MusicLayout Representation`` and ``Training
Strategy`` (§Methodology), plus §Experiments ``Datasets``: this produces the
aligned c/l/a records from extracted layouts and frozen 5-Hz codes. It uses
task-specific caption context, validates MusicLayout plans, and removes rows without
audio supervision before the paper's post-filter deterministic 9:1 split.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)
_TEXTURE_FIELD_RE = re.compile(r"\btexture=([a-z0-9_+-]+)")
_TEXTURE_PHRASE_RE = re.compile(
    r"\b(?:sparse|medium|med|dense)\s+([a-z0-9_+-]+)\s+texture\b",
    re.IGNORECASE,
)
_ROLES_BLOCK_RE = re.compile(r"<roles>\s*(.*?)\s*</roles>", re.DOTALL)
MIN_AUDIO_CODE = 0
MAX_AUDIO_CODE = 63999
_SEGMENT_PROFILE_FIELDS = (
    "descriptive_profile",
    "structural_profile",
    "label",
    "label_confidence",
    "family_id",
    "family_role",
    "repeat_neighbors",
)

from musiclayout.schema import serialize_song, validate_layout_text


def _normalize_plan_text(plan_text: str) -> str:
    """Normalize serialized layout text to wrapper-free multi-line block."""
    text = (plan_text or "").strip()
    if not text:
        return ""
    lines = text.splitlines()
    if lines and lines[0].strip() == "<layout>":
        lines = lines[1:]
    if lines and lines[-1].strip() == "</layout>":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def extract_cot_metadata(song: dict) -> dict:
    """Extract CoT metadata fields from a song record.

    Maps song record fields to the emitted CoT format:
      bpm, caption, duration, genres, keyscale, language, timesignature
    """
    # BPM from tempo_map (use first entry)
    tempo_map = song.get("tempo_map", [])
    bpm = None
    if tempo_map and isinstance(tempo_map, list):
        bpm = int(round(tempo_map[0].get("bpm", 120)))

    # Duration
    duration = song.get("duration_sec")
    if duration is not None:
        duration = int(round(float(duration)))

    # Time signature
    time_sig = song.get("time_signature", "4/4")
    # ACE-Step uses single digit: 2, 3, 4, or 6
    ts_map = {"2/4": "2", "3/4": "3", "4/4": "4", "6/8": "6"}
    timesignature = ts_map.get(time_sig, "4")

    return {
        "bpm": bpm or 120,
        "caption": build_caption(song),
        "duration": duration or 180,
        "genres": song.get("genre", "unknown"),
        "keyscale": song.get("key_signature", "C Major"),
        "language": "unknown",
        "timesignature": timesignature,
    }


def build_caption(song: dict, *, prefer_model_caption: bool = True) -> str:
    """Build a whole-song caption.

    Prefer the model caption so training learns from audible instrumentation and
    role descriptions. Fall back to metadata when no model caption is present.
    """
    if prefer_model_caption:
        model_caption = str(
            song.get("caption_overall")
            or song.get("overall_caption")
            or song.get("caption")
            or ""
        ).strip()
        if model_caption:
            return model_caption

    duration = song.get("duration_sec", 0)
    tempo_map = song.get("tempo_map", [])
    bpm = int(round(tempo_map[0].get("bpm", 120))) if tempo_map else 120
    time_sig = song.get("time_signature", "4/4")

    parts = []
    parts.append(f"An instrumental song in {time_sig} at {bpm} BPM")
    if duration:
        mins = int(duration // 60)
        secs = int(duration % 60)
        parts.append(f"lasting {mins}:{secs:02d}")

    return ", ".join(parts) + "."


_DROP_CAPTION_PATTERNS = (
    r"\b(chord|cadence|diatonic|chromatic|major|minor|maj7|m7|dim|aug)\b",
    r"\b(panned|stereo|mix|production|low-end|spatial|centered)\b",
    r"\b(timestamp|between\s+\d|seconds|duration)\b",
    r"\b(likely|probably|suggests|appears to)\b",
)
_PREFER_CAPTION_PATTERNS = (
    r"\b(style|genre|jazz|rock|latin|funk|pop|orchestral|cinematic|electronic|chiptune|salsa|mambo|lounge)\b",
    r"\b(mood|bright|dark|warm|energetic|relaxed|joyful|tense|dramatic|playful|smooth)\b",
    r"\b(tempo|groove|rhythm|pulse|beat|swing|danceable)\b",
    r"\b(instrument|drums|bass|guitar|piano|synth|strings|brass|saxophone|percussion|lead|pad)\b",
    r"\b(arrangement|texture|layer|build|breakdown|theme|melody)\b",
)


def _split_caption_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return []
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]


def _caption_sentence_score(sentence: str, index: int) -> float:
    lowered = sentence.lower()
    score = 0.0
    for pattern in _PREFER_CAPTION_PATTERNS:
        if re.search(pattern, lowered):
            score += 1.0
    for pattern in _DROP_CAPTION_PATTERNS:
        if re.search(pattern, lowered):
            score -= 1.25
    if index == 0:
        score += 1.0
    word_count = len(sentence.split())
    if 10 <= word_count <= 45:
        score += 0.5
    if word_count > 70:
        score -= 1.0
    return score


def _clip_caption_sentence(sentence: str, max_words: int) -> str:
    words = sentence.split()
    if len(words) <= max_words:
        return sentence
    clipped = " ".join(words[:max_words]).rstrip(" ,;:")
    return clipped + "."


def _first_sentence_word_cap(max_words: int) -> int:
    return max(20, min(55, max_words // 2))


def shorten_overall_caption(caption: str, *, min_words: int = 35, max_words: int = 90) -> str:
    """Compress a long model caption into high-level conditioning text."""
    sentences = _split_caption_sentences(caption)
    if not sentences:
        return ""
    if len(caption.split()) <= max_words:
        return " ".join(sentences)

    lead = _clip_caption_sentence(sentences[0], _first_sentence_word_cap(max_words))
    selected_texts = [lead]
    total_words = len(lead.split())

    ranked = sorted(
        enumerate(sentences),
        key=lambda item: (-_caption_sentence_score(item[1], item[0]), item[0]),
    )
    for index, sentence in ranked:
        if index == 0:
            continue
        words = len(sentence.split())
        if selected_texts and total_words + words > max_words:
            continue
        selected_texts.append(sentence)
        total_words += words
        if total_words >= min_words and len(selected_texts) >= 2:
            break
    if not selected_texts:
        selected_texts = [sentences[0]]

    shortened = " ".join(selected_texts)
    words = shortened.split()
    if len(words) <= max_words:
        return shortened
    clipped = " ".join(words[:max_words]).rstrip(" ,;:")
    return clipped + "."


def first_caption_sentence(caption: str) -> str:
    sentences = _split_caption_sentences(caption)
    return sentences[0] if sentences else str(caption or "").strip()


def build_training_record(
    song: dict,
    codes_data: dict,
    split: str = "train",
) -> dict:
    """Build a single training record from song + codes data."""
    song_id = song["id"]
    plan_text = _normalize_plan_text(serialize_song(song))

    layout_text = f"<layout>\n{plan_text}\n</layout>"
    validation = validate_layout_text(layout_text)
    if not validation.ok:
        raise ValueError(
            f"Serialized MusicLayout plan for {song_id} is invalid: "
            f"{validation.errors}"
        )

    caption_raw = build_caption(song)
    caption_plan = shorten_overall_caption(caption_raw)
    caption_layout2audio = first_caption_sentence(caption_plan)

    # CoT metadata
    cot_metadata = extract_cot_metadata(song)
    cot_metadata["caption"] = caption_plan

    # Audio codes
    audio_codes = normalize_audio_codes(codes_data["codes"], song_id=song_id)
    record = {
        "song_id": song_id,
        "caption": caption_plan,
        "lyrics": "",  # Instrumental dataset
        "cot_metadata": cot_metadata,
        "plan_text": plan_text,
        "schema_version": "musiclayout",
        "audio_codes": audio_codes,
        "num_codes": len(audio_codes),
        "duration_sec": song.get("duration_sec", 0),
        "split": split,
    }
    record.update(
        {
            "caption_raw": caption_raw,
            "caption_plan": caption_plan,
            "caption_cot_plan": caption_plan,
            "caption_layout2audio": caption_layout2audio,
            "caption_cot_layout2audio": caption_layout2audio,
        }
    )
    return record


def normalize_audio_codes(codes: object, *, song_id: str = "") -> List[int]:
    """Validate and normalize ACE-Step 5Hz audio-code ids."""
    if not isinstance(codes, list):
        raise ValueError(f"audio_codes for {song_id or '<unknown>'} must be a list.")
    normalized: List[int] = []
    for index, value in enumerate(codes):
        if isinstance(value, bool):
            raise ValueError(
                f"Invalid audio code for {song_id or '<unknown>'} at index {index}: "
                f"{value!r} is not an integer code."
            )
        try:
            code = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid audio code for {song_id or '<unknown>'} at index {index}: "
                f"{value!r} is not an integer code."
            ) from exc
        if str(value).strip() != str(code) and not (
            isinstance(value, float) and value.is_integer()
        ):
            raise ValueError(
                f"Invalid audio code for {song_id or '<unknown>'} at index {index}: "
                f"{value!r} is not an integer code."
            )
        if code < MIN_AUDIO_CODE or code > MAX_AUDIO_CODE:
            raise ValueError(
                f"Invalid audio code for {song_id or '<unknown>'} at index {index}: "
                f"{code} outside [{MIN_AUDIO_CODE}, {MAX_AUDIO_CODE}]."
            )
        normalized.append(code)
    if not normalized:
        raise ValueError(f"audio_codes for {song_id or '<unknown>'} is empty.")
    return normalized


def summarize_plan_diagnostics(records: Iterable[dict]) -> dict:
    """Summarize plan tokens that can silently degrade layout2audio conditioning."""
    texture_counts: Counter[str] = Counter()
    texture_phrase_counts: Counter[str] = Counter()
    role_counts: Counter[str] = Counter()
    program_role_tuples = 0
    rows = 0
    schema_counts: Counter[str] = Counter()

    for record in records:
        rows += 1
        schema = record.get("schema_version")
        if schema:
            schema_counts[str(schema)] += 1
        plan_text = str(record.get("plan_text") or "")
        texture_counts.update(_TEXTURE_FIELD_RE.findall(plan_text))
        texture_phrase_counts.update(
            match.lower().replace("-", "_")
            for match in _TEXTURE_PHRASE_RE.findall(plan_text)
        )
        for block in _ROLES_BLOCK_RE.findall(plan_text):
            for item in block.split("|"):
                role_tuple = item.strip()
                if not role_tuple:
                    continue
                first_field = role_tuple.split(":", 1)[0].strip()
                if not first_field:
                    continue
                role_counts[first_field] += 1
                if first_field.startswith(("program_", "drum_program_")):
                    program_role_tuples += 1

    texture_total = sum(texture_counts.values())
    texture_phrase_total = sum(texture_phrase_counts.values())
    role_total = sum(role_counts.values())
    texture_dominant_value, texture_dominant_count = (
        texture_counts.most_common(1)[0] if texture_counts else ("", 0)
    )
    texture_phrase_dominant_value, texture_phrase_dominant_count = (
        texture_phrase_counts.most_common(1)[0] if texture_phrase_counts else ("", 0)
    )
    return {
        "rows": rows,
        "schema_counts": dict(schema_counts),
        "texture_counts": dict(texture_counts),
        "texture_total": texture_total,
        "texture_other_ratio": (
            texture_counts.get("other", 0) / texture_total if texture_total else 0.0
        ),
        "texture_dominant_value": texture_dominant_value,
        "texture_dominant_ratio": (
            texture_dominant_count / texture_total if texture_total else 0.0
        ),
        "texture_phrase_counts": dict(texture_phrase_counts),
        "texture_phrase_total": texture_phrase_total,
        "texture_phrase_other_ratio": (
            texture_phrase_counts.get("other", 0) / texture_phrase_total
            if texture_phrase_total
            else 0.0
        ),
        "texture_phrase_dominant_value": texture_phrase_dominant_value,
        "texture_phrase_dominant_ratio": (
            texture_phrase_dominant_count / texture_phrase_total
            if texture_phrase_total
            else 0.0
        ),
        "role_counts": dict(role_counts),
        "role_total": role_total,
        "program_role_tuples": program_role_tuples,
    }


def summarize_training_jsonl_diagnostics(
    path: str,
    *,
    max_records: Optional[int] = None,
) -> dict:
    """Stream plan diagnostics from a training JSONL without loading model weights."""
    def _iter_records():
        with open(path) as f:
            for index, line in enumerate(f):
                if max_records is not None and index >= max_records:
                    break
                if line.strip():
                    yield json.loads(line)

    stats = summarize_plan_diagnostics(_iter_records())
    stats["path"] = path
    stats["max_records"] = max_records
    return stats


def _load_tokenizer_for_audio_label_filter(model_path: str):
    from transformers import AutoTokenizer

    from musiclayout.layout_lm import PLAN_SPECIAL_TOKENS

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.add_special_tokens({"additional_special_tokens": PLAN_SPECIAL_TOKENS})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def filter_zero_audio_label_records(
    records: List[dict],
    tokenizer,
    *,
    max_seq_len: int = 4096,
    task_type: str = "layout2audio",
) -> tuple[List[dict], List[dict]]:
    """Drop rows whose audio target is fully truncated after tokenization."""
    from musiclayout.format_chat import build_training_features

    kept: List[dict] = []
    dropped: List[dict] = []
    for record in records:
        features = build_training_features(
            record=record,
            tokenizer=tokenizer,
            task_type=task_type,
            max_seq_len=int(max_seq_len),
        )
        audio_label_count = int((features["labels"] != -100).sum().item())
        audio_mask_count = int(features["audio_mask"].sum().item())
        if audio_label_count <= 0:
            dropped.append(
                {
                    "song_id": record.get("song_id"),
                    "split": record.get("split"),
                    "schema_version": record.get("schema_version"),
                    "num_codes": len(record.get("audio_codes", [])),
                    "audio_mask_count": audio_mask_count,
                    "plan_chars": len(str(record.get("plan_text") or "")),
                    "caption_words": len(str(record.get("caption") or "").split()),
                }
            )
            continue
        kept.append(record)
    return kept, dropped


def _format_top_counts(counts: Dict[str, int], *, limit: int = 8) -> str:
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ", ".join(f"{key}={value}" for key, value in ordered[:limit])


def _log_plan_diagnostics(records: List[dict]) -> None:
    stats = summarize_plan_diagnostics(records)
    texture_total = int(stats["texture_total"])
    if texture_total:
        other_ratio = float(stats["texture_other_ratio"])
        dominant_ratio = float(stats["texture_dominant_ratio"])
        dominant_value = str(stats["texture_dominant_value"])
        logger.info(
            "Plan textures: total=%d other_ratio=%.3f dominant=%s:%.3f top=%s",
            texture_total,
            other_ratio,
            dominant_value,
            dominant_ratio,
            _format_top_counts(stats["texture_counts"]),
        )
        if other_ratio >= 0.90 and texture_total >= 20:
            logger.warning(
                "Plan texture distribution is %.1f%% `other`; this usually means "
                "source rows are missing descriptive_profile.texture_profile and "
                "can weaken layout2audio conditioning.",
                other_ratio * 100.0,
            )
        elif dominant_ratio >= 0.95 and texture_total >= 20:
            logger.warning(
                "Plan texture distribution is %.1f%% `%s`; this usually means "
                "source rows have collapsed descriptive_profile.texture_profile "
                "and can weaken layout2audio conditioning.",
                dominant_ratio * 100.0,
                dominant_value,
            )
    texture_phrase_total = int(stats["texture_phrase_total"])
    if texture_phrase_total:
        phrase_other_ratio = float(stats["texture_phrase_other_ratio"])
        phrase_dominant_ratio = float(stats["texture_phrase_dominant_ratio"])
        phrase_dominant_value = str(stats["texture_phrase_dominant_value"])
        logger.info(
            "Plan texture phrases: total=%d other_ratio=%.3f dominant=%s:%.3f top=%s",
            texture_phrase_total,
            phrase_other_ratio,
            phrase_dominant_value,
            phrase_dominant_ratio,
            _format_top_counts(stats["texture_phrase_counts"]),
        )
        if phrase_other_ratio >= 0.90 and texture_phrase_total >= 20:
            logger.warning(
                "Plan natural-language texture phrases are %.1f%% `other`; "
                "this usually means source rows lost texture_profile.",
                phrase_other_ratio * 100.0,
            )

    role_total = int(stats["role_total"])
    if role_total:
        logger.info(
            "Plan role first fields: total=%d top=%s",
            role_total,
            _format_top_counts(stats["role_counts"]),
        )
        if int(stats["program_role_tuples"]) > 0:
            logger.warning(
                "MusicLayout contains %d exact MIDI program role tuples; expected "
                "the normalized instrument-category vocabulary.",
                int(stats["program_role_tuples"]),
            )


def _load_caption_overrides(caption_source_jsonl: Optional[str]) -> Dict[str, dict]:
    if not caption_source_jsonl:
        return {}
    overrides: Dict[str, dict] = {}
    with open(caption_source_jsonl) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            song_id = row.get("id") or row.get("song_id")
            if not song_id:
                continue
            caption = (
                row.get("caption_overall")
                or row.get("overall_caption")
                or row.get("caption")
            )
            if caption:
                overrides[str(song_id)] = {
                    "caption_overall": caption,
                    "caption": caption,
                }
    logger.info(
        "Loaded %d caption overrides from %s",
        len(overrides),
        caption_source_jsonl,
    )
    return overrides


def _load_profile_overrides(profile_source_jsonl: Optional[str]) -> Dict[str, dict]:
    """Load lightweight non-role segment fields from a canonical source JSONL."""
    if not profile_source_jsonl:
        return {}
    overrides: Dict[str, dict] = {}
    with open(profile_source_jsonl) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            song_id = row.get("id") or row.get("song_id")
            if not song_id:
                continue
            segments = []
            for segment in row.get("segments", []):
                item = {
                    field: segment[field]
                    for field in _SEGMENT_PROFILE_FIELDS
                    if field in segment
                }
                item["segment_id"] = segment.get("segment_id")
                segments.append(item)
            overrides[str(song_id)] = {
                "relations": row.get("relations"),
                "segments": segments,
            }
    logger.info(
        "Loaded %d profile override rows from %s",
        len(overrides),
        profile_source_jsonl,
    )
    return overrides


def _load_role_overrides(role_source_jsonl: Optional[str]) -> Dict[str, dict]:
    """Load canonical segment roles by song id and segment id."""
    if not role_source_jsonl:
        return {}
    overrides: Dict[str, dict] = {}
    with open(role_source_jsonl) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            song_id = row.get("id") or row.get("song_id")
            if not song_id:
                continue
            overrides[str(song_id)] = {
                "segments": [
                    {
                        "segment_id": segment.get("segment_id"),
                        "roles": segment.get("roles", []),
                    }
                    for segment in row.get("segments", [])
                ],
            }
    logger.info(
        "Loaded %d role override rows from %s",
        len(overrides),
        role_source_jsonl,
    )
    return overrides


def _load_split_overrides(split_source_jsonl: Optional[str]) -> Dict[str, str]:
    """Load split assignment by song id from a training/layout JSONL."""
    if not split_source_jsonl:
        return {}
    overrides: Dict[str, str] = {}
    with open(split_source_jsonl) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            song_id = row.get("song_id") or row.get("id")
            split = row.get("split")
            if song_id and split is not None:
                overrides[str(song_id)] = str(split)
    logger.info(
        "Loaded %d split overrides from %s",
        len(overrides),
        split_source_jsonl,
    )
    return overrides


def _load_order_override(order_source_jsonl: Optional[str]) -> Dict[str, int]:
    """Load output row order by song id from a reference JSONL."""
    if not order_source_jsonl:
        return {}
    order: Dict[str, int] = {}
    with open(order_source_jsonl) as f:
        for index, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            song_id = row.get("song_id") or row.get("id")
            if song_id and str(song_id) not in order:
                order[str(song_id)] = index
    logger.info(
        "Loaded %d order overrides from %s",
        len(order),
        order_source_jsonl,
    )
    return order


def _merge_segment_fields_by_id(
    target_segments: List[dict],
    source_segments: List[dict],
    fields: tuple[str, ...],
) -> tuple[List[dict], int, int]:
    source_by_id = {
        str(segment.get("segment_id")): segment
        for segment in source_segments
        if segment.get("segment_id") is not None
    }
    allow_index_fallback = not source_by_id
    restored_segments = []
    matched_segments = 0
    for index, segment in enumerate(target_segments):
        restored = dict(segment)
        source = source_by_id.get(str(segment.get("segment_id")))
        if source is None and allow_index_fallback and index < len(source_segments):
            source = source_segments[index]
        if source is not None:
            matched_segments += 1
            for field in fields:
                if field in source:
                    restored[field] = source[field]
        restored_segments.append(restored)
    return restored_segments, matched_segments, len(target_segments)


def _apply_profile_override_with_stats(
    song: dict,
    profile_override: dict,
) -> tuple[dict, int, int]:
    """Restore non-role segment fields and report matched/total target segments."""
    if not profile_override:
        return song, 0, 0

    merged = dict(song)
    restored_segments, matched_segments, total_segments = _merge_segment_fields_by_id(
        list(song.get("segments", [])),
        list(profile_override.get("segments") or []),
        _SEGMENT_PROFILE_FIELDS,
    )
    merged["segments"] = restored_segments
    if (
        profile_override.get("relations") is not None
        and matched_segments == len(restored_segments)
    ):
        merged["relations"] = profile_override["relations"]
    return merged, matched_segments, total_segments


def _apply_role_override_with_stats(
    song: dict,
    role_override: dict,
) -> tuple[dict, int, int]:
    """Restore canonical segment roles and report matched/total target segments."""
    if not role_override:
        return song, 0, 0

    merged = dict(song)
    restored_segments, matched_segments, total_segments = _merge_segment_fields_by_id(
        list(song.get("segments", [])),
        list(role_override.get("segments") or []),
        ("roles",),
    )
    merged["segments"] = restored_segments
    return merged, matched_segments, total_segments


def apply_profile_override(song: dict, profile_override: dict) -> dict:
    """Restore non-role segment fields while keeping roles from the main row."""
    merged, _matched, _total = _apply_profile_override_with_stats(
        song,
        profile_override,
    )
    return merged


def run_build(
    songs_jsonl: str,
    codes_dir: str,
    output_path: str,
    dev_ratio: float = 0.1,
    test_ratio: float = 0.0,
    caption_source_jsonl: Optional[str] = None,
    profile_source_jsonl: Optional[str] = None,
    role_source_jsonl: Optional[str] = None,
    split_source_jsonl: Optional[str] = None,
    order_source_jsonl: Optional[str] = None,
    require_caption_source_match: bool = False,
    min_duration_sec: float = 0.0,
    min_profile_song_match_ratio: float = 0.99,
    min_profile_segment_match_ratio: float = 0.99,
    min_role_song_match_ratio: float = 0.99,
    min_role_segment_match_ratio: float = 0.99,
    min_split_match_ratio: float = 0.99,
    min_order_match_ratio: float = 0.99,
    drop_zero_audio_label_rows: bool = False,
    audio_label_filter_tokenizer: Optional[str] = None,
    audio_label_filter_max_seq_len: int = 4096,
    audio_label_filter_task_type: str = "layout2audio",
):
    """Build the training JSONL file."""
    # Load songs
    with open(songs_jsonl) as f:
        songs = [json.loads(line) for line in f if line.strip()]
    logger.info(f"Loaded {len(songs)} songs from {songs_jsonl}")
    caption_overrides = _load_caption_overrides(caption_source_jsonl)
    profile_overrides = _load_profile_overrides(profile_source_jsonl)
    role_overrides = _load_role_overrides(role_source_jsonl)
    split_overrides = _load_split_overrides(split_source_jsonl)
    order_overrides = _load_order_override(order_source_jsonl)
    if require_caption_source_match:
        if not caption_source_jsonl:
            raise ValueError(
                "--require-caption-source-match requires --caption-source-jsonl."
            )

    # Load audio codes
    codes_map: Dict[str, dict] = {}
    if os.path.isdir(codes_dir):
        for fname in os.listdir(codes_dir):
            if fname.endswith(".codes.json"):
                fpath = os.path.join(codes_dir, fname)
                with open(fpath) as f:
                    data = json.load(f)
                codes_map[data["pair_id"]] = data
    logger.info(f"Loaded {len(codes_map)} audio code files from {codes_dir}")

    # Match songs to codes and build records
    records = []
    skipped = []
    skipped_short = []
    skipped_missing_caption = []
    profile_applied = 0
    profile_missing = 0
    profile_segment_matched = 0
    profile_segment_total = 0
    role_applied = 0
    role_missing = 0
    role_segment_matched = 0
    role_segment_total = 0
    for song in songs:
        song_id = song["id"]
        if song_id not in codes_map:
            skipped.append(song_id)
            continue
        duration = float(song.get("duration_sec") or 0.0)
        if min_duration_sec > 0 and duration < min_duration_sec:
            skipped_short.append(song_id)
            continue
        if require_caption_source_match and song_id not in caption_overrides:
            skipped_missing_caption.append(song_id)
            continue
        if profile_overrides:
            profile = profile_overrides.get(str(song_id))
            if profile is not None:
                song, matched_segments, total_segments = _apply_profile_override_with_stats(
                    song,
                    profile,
                )
                if total_segments:
                    song_match_ratio = matched_segments / total_segments
                    if song_match_ratio < float(min_profile_segment_match_ratio):
                        raise ValueError(
                            "Profile override segment match ratio is too low for "
                            f"{song_id}: {song_match_ratio:.3f} "
                            f"({matched_segments}/{total_segments}). "
                            "This usually means --profile-source-jsonl does not "
                            "share segment_id alignment with --songs-jsonl."
                        )
                profile_applied += 1
                profile_segment_matched += matched_segments
                profile_segment_total += total_segments
            else:
                profile_missing += 1
        if role_overrides:
            role_override = role_overrides.get(str(song_id))
            if role_override is not None:
                song, matched_segments, total_segments = _apply_role_override_with_stats(
                    song,
                    role_override,
                )
                if total_segments:
                    song_match_ratio = matched_segments / total_segments
                    if song_match_ratio < float(min_role_segment_match_ratio):
                        raise ValueError(
                            "Role override segment match ratio is too low for "
                            f"{song_id}: {song_match_ratio:.3f} "
                            f"({matched_segments}/{total_segments}). "
                            "This usually means --role-source-jsonl does not "
                            "share segment_id alignment with --songs-jsonl."
                        )
                role_applied += 1
                role_segment_matched += matched_segments
                role_segment_total += total_segments
            else:
                role_missing += 1
        if song_id in caption_overrides:
            song = {**song, **caption_overrides[song_id]}
        records.append(
            build_training_record(song, codes_map[song_id])
        )

    if drop_zero_audio_label_rows:
        tokenizer_path = (
            audio_label_filter_tokenizer
            or "third_party/ACE-Step-1.5/checkpoints/acestep-5Hz-lm-1.7B"
        )
        tokenizer = _load_tokenizer_for_audio_label_filter(tokenizer_path)
        records, dropped_zero_audio = filter_zero_audio_label_records(
            records,
            tokenizer,
            max_seq_len=audio_label_filter_max_seq_len,
            task_type=audio_label_filter_task_type,
        )
        if dropped_zero_audio:
            report_path = output_path + ".dropped_zero_audio_labels.jsonl"
            os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
            with open(report_path, "w") as f:
                for row in dropped_zero_audio:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            logger.warning(
                "Dropped %d rows with zero surviving %s labels under max_seq_len=%d; "
                "report=%s",
                len(dropped_zero_audio),
                audio_label_filter_task_type,
                int(audio_label_filter_max_seq_len),
                report_path,
            )
        if not records:
            raise ValueError(
                "All records were dropped by zero-audio-label filtering; "
                "increase max_seq_len or shorten the layout schema."
            )

    if skipped:
        logger.warning(f"Skipped {len(skipped)} songs without codes: {skipped[:5]}...")
    if skipped_short:
        logger.warning(
            "Skipped %d songs shorter than %.2fs: %s...",
            len(skipped_short),
            min_duration_sec,
            skipped_short[:5],
        )
    if skipped_missing_caption:
        logger.warning(
            "Skipped %d songs without a matching caption-source row: %s...",
            len(skipped_missing_caption),
            skipped_missing_caption[:5],
        )
    if profile_overrides:
        profile_song_total = profile_applied + profile_missing
        song_match_ratio = (
            profile_applied / profile_song_total if profile_song_total else 0.0
        )
        segment_match_ratio = (
            profile_segment_matched / profile_segment_total
            if profile_segment_total
            else 0.0
        )
        logger.info(
            "Applied profile overrides to %d records; missing profile rows for %d retained records; "
            "matched %d/%d target segments (%.3f); song_match_ratio=%.3f",
            profile_applied,
            profile_missing,
            profile_segment_matched,
            profile_segment_total,
            segment_match_ratio,
            song_match_ratio,
        )
        if song_match_ratio < float(min_profile_song_match_ratio):
            raise ValueError(
                "Profile override song match ratio is too low: "
                f"{song_match_ratio:.3f} ({profile_applied}/{profile_song_total}). "
                "This usually means --profile-source-jsonl does not cover the "
                "retained rows from --songs-jsonl, leaving some profiles uncorrected."
            )
        if segment_match_ratio < float(min_profile_segment_match_ratio):
            raise ValueError(
                "Profile override segment match ratio is too low: "
                f"{segment_match_ratio:.3f} "
                f"({profile_segment_matched}/{profile_segment_total}). "
                "This usually means --profile-source-jsonl does not share segment_id "
                "alignment with --songs-jsonl."
            )

    if role_overrides:
        role_song_total = role_applied + role_missing
        song_match_ratio = role_applied / role_song_total if role_song_total else 0.0
        segment_match_ratio = (
            role_segment_matched / role_segment_total
            if role_segment_total
            else 0.0
        )
        logger.info(
            "Applied role overrides to %d records; missing role rows for %d retained records; "
            "matched %d/%d target segments (%.3f); song_match_ratio=%.3f",
            role_applied,
            role_missing,
            role_segment_matched,
            role_segment_total,
            segment_match_ratio,
            song_match_ratio,
        )
        if song_match_ratio < float(min_role_song_match_ratio):
            raise ValueError(
                "Role override song match ratio is too low: "
                f"{song_match_ratio:.3f} ({role_applied}/{role_song_total}). "
                "This usually means --role-source-jsonl does not cover the "
                "retained rows from --songs-jsonl, leaving some roles uncorrected."
            )
        if segment_match_ratio < float(min_role_segment_match_ratio):
            raise ValueError(
                "Role override segment match ratio is too low: "
                f"{segment_match_ratio:.3f} "
                f"({role_segment_matched}/{role_segment_total}). "
                "This usually means --role-source-jsonl does not share segment_id "
                "alignment with --songs-jsonl."
            )

    # Deterministic train/dev/test split (preserve source order for reproducibility).
    n_test = int(len(records) * test_ratio)
    n_dev = max(1, int(len(records) * dev_ratio)) if dev_ratio > 0 else 0
    if len(records) > 1 and dev_ratio > 0:
        n_dev = max(1, n_dev)
    if n_dev + n_test >= len(records):
        raise ValueError(
            f"dev/test split too large for {len(records)} records: "
            f"dev={n_dev}, test={n_test}"
        )
    for i, rec in enumerate(records):
        if i >= len(records) - n_test:
            rec["split"] = "test"
        elif i >= len(records) - n_test - n_dev:
            rec["split"] = "dev"
        else:
            rec["split"] = "train"
    if split_overrides:
        split_applied = 0
        split_missing = 0
        for rec in records:
            split = split_overrides.get(str(rec.get("song_id")))
            if split is None:
                split_missing += 1
                continue
            rec["split"] = split
            split_applied += 1
        split_total = split_applied + split_missing
        split_match_ratio = split_applied / split_total if split_total else 0.0
        logger.info(
            "Applied split overrides to %d records; missing split rows for %d retained records; "
            "split_match_ratio=%.3f",
            split_applied,
            split_missing,
            split_match_ratio,
        )
        if split_match_ratio < float(min_split_match_ratio):
            raise ValueError(
                "Split override match ratio is too low: "
                f"{split_match_ratio:.3f} ({split_applied}/{split_total}). "
                "This usually means --split-source-jsonl does not cover the retained rows."
            )
    if order_overrides:
        order_matched = sum(
            1 for rec in records if str(rec.get("song_id")) in order_overrides
        )
        order_total = len(records)
        order_match_ratio = order_matched / order_total if order_total else 0.0
        logger.info(
            "Applied order override to %d/%d records; order_match_ratio=%.3f",
            order_matched,
            order_total,
            order_match_ratio,
        )
        if order_match_ratio < float(min_order_match_ratio):
            raise ValueError(
                "Order override match ratio is too low: "
                f"{order_match_ratio:.3f} ({order_matched}/{order_total}). "
                "This usually means --order-source-jsonl does not cover the retained rows."
            )
        records.sort(
            key=lambda rec: (
                order_overrides.get(str(rec.get("song_id")), len(order_overrides)),
                str(rec.get("song_id")),
            )
        )

    # Write output
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n_train = sum(1 for r in records if r["split"] == "train")
    n_dev_actual = sum(1 for r in records if r["split"] == "dev")
    n_test_actual = sum(1 for r in records if r["split"] == "test")
    logger.info(
        f"Wrote {len(records)} records to {output_path} "
        f"(schema=musiclayout, train={n_train}, dev={n_dev_actual}, test={n_test_actual})"
    )

    # Summary stats
    if records:
        code_counts = [r["num_codes"] for r in records]
        logger.info(
            f"Audio codes: min={min(code_counts)}, max={max(code_counts)}, "
            f"mean={sum(code_counts) / len(code_counts):.0f}"
        )
        caption_word_counts = [len(str(r["caption"]).split()) for r in records]
        raw_word_counts = [
            len(str(r.get("caption_raw", r["caption"])).split()) for r in records
        ]
        logger.info(
            "Caption words: min=%d, max=%d, mean=%.1f; raw mean=%.1f",
            min(caption_word_counts),
            max(caption_word_counts),
            sum(caption_word_counts) / len(caption_word_counts),
            sum(raw_word_counts) / len(raw_word_counts),
        )
        _log_plan_diagnostics(records)


def main():
    parser = argparse.ArgumentParser(description="Build ACE-Step training JSONL")
    parser.add_argument("--songs-jsonl", required=True, help="Path to songs.jsonl")
    parser.add_argument(
        "--codes-dir", required=True, help="Directory with .codes.json files"
    )
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument(
        "--dev-ratio", type=float, default=0.1, help="Fraction for dev split"
    )
    parser.add_argument(
        "--test-ratio", type=float, default=0.0, help="Fraction for held-out test split"
    )
    parser.add_argument(
        "--caption-source-jsonl",
        default=None,
        help=(
            "Optional JSONL whose caption_overall/overall_caption/caption fields "
            "override the main rows by id."
        ),
    )
    parser.add_argument(
        "--require-caption-source-match",
        action="store_true",
        help=(
            "Skip retained songs without a matching non-empty caption in "
            "--caption-source-jsonl instead of falling back to an input-row or "
            "metadata-only caption."
        ),
    )
    parser.add_argument(
        "--profile-source-jsonl",
        default=None,
        help=(
            "Optional canonical layout JSONL whose non-role segment fields "
            "(descriptive_profile, structural_profile, labels, and family fields) "
            "override the main rows by song id and segment id."
        ),
    )
    parser.add_argument(
        "--role-source-jsonl",
        default=None,
        help=(
            "Optional canonical layout JSONL whose segment roles override the "
            "main rows by song id and segment id."
        ),
    )
    parser.add_argument(
        "--split-source-jsonl",
        default=None,
        help=(
            "Optional training/layout JSONL whose split field overrides the "
            "deterministic source-order split by song id. Use this to preserve "
            "a fixed train/dev partition when source row order changed."
        ),
    )
    parser.add_argument(
        "--order-source-jsonl",
        default=None,
        help=(
            "Optional training/layout JSONL whose song_id order is used for the "
            "output rows. Use this for deterministic reproduction when source row "
            "order changed."
        ),
    )
    parser.add_argument(
        "--min-duration-sec",
        type=float,
        default=0.0,
        help="Drop songs shorter than this duration before assigning train/dev/test splits.",
    )
    parser.add_argument(
        "--min-profile-song-match-ratio",
        type=float,
        default=0.99,
        help=(
            "When --profile-source-jsonl is used, require at least this fraction "
            "of retained target songs to have a matching profile row."
        ),
    )
    parser.add_argument(
        "--min-profile-segment-match-ratio",
        type=float,
        default=0.99,
        help=(
            "When --profile-source-jsonl is used, require at least this fraction "
            "of retained target segments to match a source profile segment."
        ),
    )
    parser.add_argument(
        "--min-role-song-match-ratio",
        type=float,
        default=0.99,
        help=(
            "When --role-source-jsonl is used, require at least this fraction "
            "of retained target songs to have matching role rows."
        ),
    )
    parser.add_argument(
        "--min-role-segment-match-ratio",
        type=float,
        default=0.99,
        help=(
            "When --role-source-jsonl is used, require at least this fraction "
            "of retained target segments to match a source role segment."
        ),
    )
    parser.add_argument(
        "--min-split-match-ratio",
        type=float,
        default=0.99,
        help=(
            "When --split-source-jsonl is used, require at least this fraction "
            "of retained rows to have a matching split assignment."
        ),
    )
    parser.add_argument(
        "--min-order-match-ratio",
        type=float,
        default=0.99,
        help=(
            "When --order-source-jsonl is used, require at least this fraction "
            "of retained rows to have a matching order assignment."
        ),
    )
    parser.add_argument(
        "--drop-zero-audio-label-rows",
        action="store_true",
        help=(
            "Tokenize records with the ACE tokenizer and drop rows whose "
            "layout2audio labels are fully truncated by max sequence length."
        ),
    )
    parser.add_argument(
        "--audio-label-filter-tokenizer",
        default=None,
        help=(
            "Tokenizer/checkpoint path used with --drop-zero-audio-label-rows. "
            "Defaults to third_party/ACE-Step-1.5/checkpoints/"
            "acestep-5Hz-lm-1.7B."
        ),
    )
    parser.add_argument(
        "--audio-label-filter-max-seq-len",
        type=int,
        default=4096,
        help="Max sequence length used by --drop-zero-audio-label-rows.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    run_build(
        songs_jsonl=args.songs_jsonl,
        codes_dir=args.codes_dir,
        output_path=args.output,
        dev_ratio=args.dev_ratio,
        test_ratio=args.test_ratio,
        caption_source_jsonl=args.caption_source_jsonl,
        profile_source_jsonl=args.profile_source_jsonl,
        role_source_jsonl=args.role_source_jsonl,
        split_source_jsonl=args.split_source_jsonl,
        order_source_jsonl=args.order_source_jsonl,
        require_caption_source_match=args.require_caption_source_match,
        min_duration_sec=args.min_duration_sec,
        min_profile_song_match_ratio=args.min_profile_song_match_ratio,
        min_profile_segment_match_ratio=args.min_profile_segment_match_ratio,
        min_role_song_match_ratio=args.min_role_song_match_ratio,
        min_role_segment_match_ratio=args.min_role_segment_match_ratio,
        min_split_match_ratio=args.min_split_match_ratio,
        min_order_match_ratio=args.min_order_match_ratio,
        drop_zero_audio_label_rows=args.drop_zero_audio_label_rows,
        audio_label_filter_tokenizer=args.audio_label_filter_tokenizer,
        audio_label_filter_max_seq_len=args.audio_label_filter_max_seq_len,
    )


if __name__ == "__main__":
    main()
