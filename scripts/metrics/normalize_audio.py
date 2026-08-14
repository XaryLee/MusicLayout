#!/usr/bin/env python3
"""Create non-destructive, evaluation-ready normalized copies of audio corpora.

The pipeline uses FFmpeg's two-pass EBU R128 loudness normalizer after mono
downmixing and sample-rate conversion. Source files are always treated as
read-only. Every normalized file is written below a separate output root and
recorded in an auditable JSONL manifest.

Paper correspondence — §Experiments ``Evaluation Metrics``: normalization is
performed before all audio metrics so systems are compared at mono 44.1-kHz
PCM16, -14 LUFS, and -1 dBTP. The manifest records source identity and measured
output properties, making this preprocessing reproducible and non-destructive.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any


AUDIO_SUFFIXES = {
    ".aac",
    ".aif",
    ".aiff",
    ".flac",
    ".m4a",
    ".mp3",
    ".ogg",
    ".opus",
    ".wav",
    ".wma",
}


@dataclass(frozen=True)
class Source:
    name: str
    root: Path
    required: bool = True
    include_regex: str | None = None
    exclude_regex: str | None = None
    expected_count: int | None = None
    selection_manifest: Path | None = None
    selection_field: str | None = None
    selection_filter_field: str | None = None
    selection_filter_value: str | None = None
    selection_filename_template: str = "{value}.wav"


@dataclass(frozen=True)
class Task:
    source: Source
    input_path: Path
    relative_path: Path
    output_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        help="JSON source registry. Relative source paths resolve from --project-root.",
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Additional source directory. Repeatable.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Project root used to resolve relative source paths.",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--sample-rate", type=int, default=44_100)
    parser.add_argument("--bit-depth", type=int, choices=(16, 24, 32), default=16)
    parser.add_argument("--target-lufs", type=float, default=-14.0)
    parser.add_argument("--true-peak-dbtp", type=float, default=-1.0)
    parser.add_argument(
        "--true-peak-safety-margin-db",
        type=float,
        default=0.5,
        help=(
            "Additional loudnorm headroom used so the independently measured "
            "final file stays below --true-peak-dbtp."
        ),
    )
    parser.add_argument("--target-lra", type=float, default=11.0)
    parser.add_argument("--loudness-tolerance-lu", type=float, default=1.0)
    parser.add_argument("--true-peak-tolerance-db", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--limit-per-source",
        type=int,
        help="Process only the first N sorted files per source for a quick validation run.",
    )
    parser.add_argument(
        "--allow-missing-sources",
        action="store_true",
        help="Skip missing required source directories instead of failing.",
    )
    parser.add_argument(
        "--allow-source-set-change",
        action="store_true",
        help=(
            "Do not fail if files are added to or removed from a source during "
            "the run. Intended only for quick validation while generation is active."
        ),
    )
    parser.add_argument(
        "--allow-count-mismatch",
        action="store_true",
        help="Allow a source count to differ from its configured expected_count.",
    )
    parser.add_argument(
        "--overwrite-output",
        action="store_true",
        help="Replace existing normalized outputs. Source files are never overwritten.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate paths and print the planned task count without converting audio.",
    )
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    return parser.parse_args()


def stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_command(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def require_tool(executable: str) -> str:
    resolved = shutil.which(executable)
    if resolved is None:
        raise FileNotFoundError(f"Required executable is not available: {executable}")
    return resolved


def parse_source_argument(value: str, project_root: Path) -> Source:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise ValueError(f"Invalid --source {value!r}; expected NAME=PATH")
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = project_root / path
    return Source(name=name.strip(), root=path.resolve(), required=True)


def load_sources(args: argparse.Namespace, project_root: Path) -> list[Source]:
    sources: list[Source] = []
    if args.config:
        config_path = args.config.expanduser()
        if not config_path.is_absolute():
            config_path = project_root / config_path
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        entries = payload.get("sources")
        if not isinstance(entries, list):
            raise ValueError(f"{config_path} must contain a sources list")
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid source entry in {config_path}: {entry!r}")
            name = str(entry["name"]).strip()
            path = Path(str(entry["path"])).expanduser()
            if not path.is_absolute():
                path = project_root / path
            sources.append(
                Source(
                    name=name,
                    root=path.resolve(),
                    required=bool(entry.get("required", True)),
                    include_regex=(
                        str(entry["include_regex"])
                        if entry.get("include_regex")
                        else None
                    ),
                    exclude_regex=(
                        str(entry["exclude_regex"])
                        if entry.get("exclude_regex")
                        else None
                    ),
                    expected_count=(
                        int(entry["expected_count"])
                        if entry.get("expected_count") is not None
                        else None
                    ),
                    selection_manifest=(
                        (
                            Path(str(entry["selection_manifest"])).expanduser()
                            if Path(
                                str(entry["selection_manifest"])
                            ).expanduser().is_absolute()
                            else (
                                project_root
                                / Path(
                                    str(entry["selection_manifest"])
                                ).expanduser()
                            )
                        ).resolve()
                        if entry.get("selection_manifest")
                        else None
                    ),
                    selection_field=(
                        str(entry["selection_field"])
                        if entry.get("selection_field")
                        else None
                    ),
                    selection_filter_field=(
                        str(entry["selection_filter_field"])
                        if entry.get("selection_filter_field")
                        else None
                    ),
                    selection_filter_value=(
                        str(entry["selection_filter_value"])
                        if entry.get("selection_filter_value") is not None
                        else None
                    ),
                    selection_filename_template=str(
                        entry.get("selection_filename_template", "{value}.wav")
                    ),
                )
            )
    sources.extend(
        parse_source_argument(value, project_root) for value in args.source
    )
    if not sources:
        raise ValueError("At least one source is required via --config or --source")
    names = [source.name for source in sources]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Duplicate source names: {duplicates}")
    return sources


def is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def validate_path_separation(sources: list[Source], output_root: Path) -> None:
    for source in sources:
        if output_root == source.root:
            raise ValueError(
                f"Output root equals source root for {source.name}: {source.root}"
            )
        if is_relative_to(output_root, source.root):
            raise ValueError(
                f"Output root must not be inside source {source.name}: "
                f"{output_root} vs {source.root}"
            )
        if is_relative_to(source.root, output_root):
            raise ValueError(
                f"Source {source.name} must not be inside output root: "
                f"{source.root} vs {output_root}"
            )


def discover_audio_paths(source: Source) -> list[Path]:
    if source.selection_manifest is not None:
        if not source.selection_field:
            raise ValueError(
                f"Source {source.name} has selection_manifest without selection_field"
            )
        if not source.selection_manifest.is_file():
            raise FileNotFoundError(
                f"Selection manifest is missing for {source.name}: "
                f"{source.selection_manifest}"
            )
        paths = []
        with source.selection_manifest.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if (
                    source.selection_filter_field
                    and str(row.get(source.selection_filter_field))
                    != source.selection_filter_value
                ):
                    continue
                if source.selection_field not in row:
                    raise ValueError(
                        f"{source.selection_manifest}:{line_number} lacks "
                        f"{source.selection_field}"
                    )
                value = str(row[source.selection_field])
                relative = Path(
                    source.selection_filename_template.format(
                        value=value,
                        **row,
                    )
                )
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(
                        f"Unsafe selected relative path for {source.name}: {relative}"
                    )
                path = source.root / relative
                if not path.is_file():
                    raise FileNotFoundError(
                        f"Selected audio is missing for {source.name}: {path}"
                    )
                paths.append(path)
        if len(paths) != len(set(paths)):
            raise ValueError(f"Selection manifest duplicates paths for {source.name}")
        return sorted(paths)
    include = re.compile(source.include_regex) if source.include_regex else None
    exclude = re.compile(source.exclude_regex) if source.exclude_regex else None
    return sorted(
        path
        for path in source.root.rglob("*")
        if (
            path.is_file()
            and path.suffix.lower() in AUDIO_SUFFIXES
            and (
                include is None
                or include.search(path.relative_to(source.root).as_posix())
            )
            and (
                exclude is None
                or not exclude.search(path.relative_to(source.root).as_posix())
            )
        )
    )


def relative_path_set_sha256(source_root: Path, paths: list[Path]) -> str:
    text = "".join(
        path.relative_to(source_root).as_posix() + "\n" for path in paths
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def discover_tasks(
    sources: list[Source],
    output_root: Path,
    *,
    limit_per_source: int | None,
    allow_missing_sources: bool,
    allow_count_mismatch: bool,
) -> tuple[list[Task], list[dict[str, Any]]]:
    tasks: list[Task] = []
    source_summaries: list[dict[str, Any]] = []
    for source in sources:
        if not source.root.is_dir():
            if source.required and not allow_missing_sources:
                raise FileNotFoundError(
                    f"Required source directory is missing: {source.name}={source.root}"
                )
            source_summaries.append(
                {
                    "name": source.name,
                    "root": str(source.root),
                    "required": source.required,
                    "status": "missing",
                    "discovered": 0,
                    "selected": 0,
                }
            )
            continue
        paths = discover_audio_paths(source)
        if (
            source.expected_count is not None
            and len(paths) != source.expected_count
            and not allow_count_mismatch
        ):
            raise ValueError(
                f"Source {source.name} has {len(paths)} canonical files; "
                f"expected {source.expected_count}"
            )
        selected = paths[:limit_per_source] if limit_per_source else paths
        for input_path in selected:
            relative = input_path.relative_to(source.root)
            output_relative = relative.with_suffix(".wav")
            tasks.append(
                Task(
                    source=source,
                    input_path=input_path,
                    relative_path=relative,
                    output_path=output_root / source.name / output_relative,
                )
            )
        source_summaries.append(
            {
                "name": source.name,
                "root": str(source.root),
                "required": source.required,
                "include_regex": source.include_regex,
                "exclude_regex": source.exclude_regex,
                "expected_count": source.expected_count,
                "selection_manifest": (
                    str(source.selection_manifest)
                    if source.selection_manifest
                    else None
                ),
                "selection_field": source.selection_field,
                "selection_filter": (
                    {
                        "field": source.selection_filter_field,
                        "value": source.selection_filter_value,
                    }
                    if source.selection_filter_field
                    else None
                ),
                "status": "ready",
                "discovered": len(paths),
                "selected": len(selected),
                "relative_path_set_sha256": relative_path_set_sha256(
                    source.root, paths
                ),
            }
        )
    output_paths = [task.output_path for task in tasks]
    if len(output_paths) != len(set(output_paths)):
        raise ValueError("Two inputs map to the same normalized output path")
    return tasks, source_summaries


def probe_audio(path: Path, ffprobe: str) -> dict[str, Any]:
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        (
            "stream=codec_name,sample_fmt,sample_rate,channels,channel_layout,"
            "bits_per_sample,bits_per_raw_sample,duration:"
            "format=format_name,duration,size"
        ),
        "-of",
        "json",
        str(path),
    ]
    completed = run_command(command)
    if completed.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {completed.stderr.strip()}")
    payload = json.loads(completed.stdout)
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError(f"No audio stream found in {path}")
    return {"stream": streams[0], "format": payload.get("format", {})}


def parse_loudnorm_json(stderr: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    for index, character in enumerate(stderr):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(stderr[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and (
            "input_i" in value or "output_i" in value
        ):
            candidates.append(value)
    if not candidates:
        tail = stderr[-2000:].strip()
        raise RuntimeError(f"Could not parse FFmpeg loudnorm JSON. Tail:\n{tail}")
    return candidates[-1]


def mono_resample_prefix(sample_rate: int) -> str:
    return (
        f"aformat=channel_layouts=mono,"
        f"aresample={sample_rate}:resampler=soxr:precision=28"
    )


def loudnorm_analysis(
    path: Path,
    *,
    ffmpeg: str,
    sample_rate: int,
    target_lufs: float,
    true_peak_dbtp: float,
    target_lra: float,
) -> dict[str, Any]:
    filter_graph = (
        f"{mono_resample_prefix(sample_rate)},"
        f"loudnorm=I={target_lufs}:TP={true_peak_dbtp}:LRA={target_lra}:"
        "print_format=json"
    )
    command = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-nostats",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-af",
        filter_graph,
        "-f",
        "null",
        "-",
    ]
    completed = run_command(command)
    if completed.returncode != 0:
        raise RuntimeError(
            f"FFmpeg loudness analysis failed for {path}: {completed.stderr[-2000:]}"
        )
    return parse_loudnorm_json(completed.stderr)


def numeric(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def analysis_is_finite(analysis: dict[str, Any]) -> bool:
    required = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
    return all(math.isfinite(numeric(analysis.get(key))) for key in required)


def codec_for_bit_depth(bit_depth: int) -> str:
    return {16: "pcm_s16le", 24: "pcm_s24le", 32: "pcm_s32le"}[bit_depth]


def normalize_audio(
    input_path: Path,
    output_path: Path,
    analysis: dict[str, Any],
    *,
    ffmpeg: str,
    sample_rate: int,
    bit_depth: int,
    target_lufs: float,
    true_peak_dbtp: float,
    target_lra: float,
) -> tuple[dict[str, Any] | None, str]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(
        f".{output_path.stem}.tmp.{os.getpid()}.{time.time_ns()}.wav"
    )
    prefix = mono_resample_prefix(sample_rate)
    if analysis_is_finite(analysis):
        filter_graph = (
            f"{prefix},"
            f"loudnorm=I={target_lufs}:TP={true_peak_dbtp}:LRA={target_lra}:"
            f"measured_I={analysis['input_i']}:"
            f"measured_TP={analysis['input_tp']}:"
            f"measured_LRA={analysis['input_lra']}:"
            f"measured_thresh={analysis['input_thresh']}:"
            f"offset={analysis['target_offset']}:"
            "linear=true:print_format=json"
        )
        normalization_mode = "ebu_r128_two_pass"
    else:
        filter_graph = prefix
        normalization_mode = "format_only_unmeasurable_loudness"
    command = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-nostats",
        "-y",
        "-i",
        str(input_path),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-map_metadata",
        "-1",
        "-af",
        filter_graph,
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-c:a",
        codec_for_bit_depth(bit_depth),
        "-f",
        "wav",
        str(temporary),
    ]
    completed = run_command(command)
    if completed.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"FFmpeg normalization failed for {input_path}: "
            f"{completed.stderr[-2000:]}"
        )
    second_pass = (
        parse_loudnorm_json(completed.stderr)
        if normalization_mode == "ebu_r128_two_pass"
        else None
    )
    temporary.replace(output_path)
    return second_pass, normalization_mode


def attenuate_audio(
    path: Path,
    *,
    gain_db: float,
    ffmpeg: str,
    sample_rate: int,
    bit_depth: int,
) -> None:
    if gain_db >= 0:
        raise ValueError("attenuate_audio only accepts negative gain")
    temporary = path.with_name(
        f".{path.stem}.attenuate.{os.getpid()}.{time.time_ns()}.wav"
    )
    command = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-nostats",
        "-y",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-map_metadata",
        "-1",
        "-af",
        f"volume={gain_db:.6f}dB",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-c:a",
        codec_for_bit_depth(bit_depth),
        "-f",
        "wav",
        str(temporary),
    ]
    completed = run_command(command)
    if completed.returncode != 0:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"FFmpeg post-normalization attenuation failed for {path}: "
            f"{completed.stderr[-2000:]}"
        )
    temporary.replace(path)


def duration_seconds(probe: dict[str, Any]) -> float:
    stream_value = probe["stream"].get("duration")
    format_value = probe["format"].get("duration")
    for value in (stream_value, format_value):
        parsed = numeric(value)
        if math.isfinite(parsed):
            return parsed
    return math.nan


def validate_output(
    *,
    output_probe: dict[str, Any],
    input_probe: dict[str, Any],
    second_pass: dict[str, Any] | None,
    output_analysis: dict[str, Any] | None,
    sample_rate: int,
    bit_depth: int,
    target_lufs: float,
    true_peak_dbtp: float,
    loudness_tolerance_lu: float,
    true_peak_tolerance_db: float,
) -> list[str]:
    warnings: list[str] = []
    stream = output_probe["stream"]
    expected_codec = codec_for_bit_depth(bit_depth)
    if stream.get("codec_name") != expected_codec:
        warnings.append(
            f"codec={stream.get('codec_name')} expected={expected_codec}"
        )
    if int(stream.get("sample_rate", 0)) != sample_rate:
        warnings.append(
            f"sample_rate={stream.get('sample_rate')} expected={sample_rate}"
        )
    if int(stream.get("channels", 0)) != 1:
        warnings.append(f"channels={stream.get('channels')} expected=1")
    reported_bits = int(
        stream.get("bits_per_sample")
        or stream.get("bits_per_raw_sample")
        or 0
    )
    if reported_bits and reported_bits != bit_depth:
        warnings.append(f"bit_depth={reported_bits} expected={bit_depth}")
    input_duration = duration_seconds(input_probe)
    output_duration = duration_seconds(output_probe)
    if math.isfinite(input_duration) and math.isfinite(output_duration):
        tolerance = max(0.05, 2.0 / sample_rate)
        if abs(input_duration - output_duration) > tolerance:
            warnings.append(
                f"duration_delta_sec={output_duration - input_duration:.6f}"
            )
    measurement = output_analysis or second_pass
    if measurement is not None:
        output_i = numeric(
            measurement.get("input_i")
            if output_analysis is not None
            else measurement.get("output_i")
        )
        output_tp = numeric(
            measurement.get("input_tp")
            if output_analysis is not None
            else measurement.get("output_tp")
        )
        if (
            math.isfinite(output_i)
            and abs(output_i - target_lufs) > loudness_tolerance_lu
        ):
            warnings.append(
                f"output_lufs={output_i:.3f} target={target_lufs:.3f}"
            )
        if (
            math.isfinite(output_tp)
            and output_tp > true_peak_dbtp + true_peak_tolerance_db
        ):
            warnings.append(
                f"output_true_peak_dbtp={output_tp:.3f} "
                f"limit={true_peak_dbtp:.3f}"
            )
    return warnings


def validate_existing_output(
    *,
    output_probe: dict[str, Any],
    output_analysis: dict[str, Any],
    sample_rate: int,
    bit_depth: int,
    target_lufs: float,
    true_peak_dbtp: float,
    loudness_tolerance_lu: float,
    true_peak_tolerance_db: float,
) -> list[str]:
    warnings = validate_output(
        output_probe=output_probe,
        input_probe=output_probe,
        second_pass=None,
        output_analysis=None,
        sample_rate=sample_rate,
        bit_depth=bit_depth,
        target_lufs=target_lufs,
        true_peak_dbtp=true_peak_dbtp,
        loudness_tolerance_lu=loudness_tolerance_lu,
        true_peak_tolerance_db=true_peak_tolerance_db,
    )
    measured_lufs = numeric(output_analysis.get("input_i"))
    measured_true_peak = numeric(output_analysis.get("input_tp"))
    if (
        math.isfinite(measured_lufs)
        and abs(measured_lufs - target_lufs) > loudness_tolerance_lu
    ):
        warnings.append(
            f"existing_output_lufs={measured_lufs:.3f} target={target_lufs:.3f}"
        )
    if (
        math.isfinite(measured_true_peak)
        and measured_true_peak > true_peak_dbtp + true_peak_tolerance_db
    ):
        warnings.append(
            f"existing_output_true_peak_dbtp={measured_true_peak:.3f} "
            f"limit={true_peak_dbtp:.3f}"
        )
    return warnings


def stat_identity(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "inode": stat.st_ino,
    }


def process_task(task: Task, args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    input_stat_before = stat_identity(task.input_path)
    normalization_true_peak = (
        args.true_peak_dbtp - args.true_peak_safety_margin_db
    )
    base = {
        "source": task.source.name,
        "source_root": str(task.source.root),
        "relative_path": task.relative_path.as_posix(),
        "input_path": str(task.input_path),
        "output_path": str(task.output_path),
        "input_stat_before": input_stat_before,
    }
    try:
        if task.output_path.exists() and not args.overwrite_output:
            input_probe = probe_audio(task.input_path, args.ffprobe)
            output_probe = probe_audio(task.output_path, args.ffprobe)
            output_analysis = loudnorm_analysis(
                task.output_path,
                ffmpeg=args.ffmpeg,
                sample_rate=args.sample_rate,
                target_lufs=args.target_lufs,
                true_peak_dbtp=normalization_true_peak,
                target_lra=args.target_lra,
            )
            warnings = validate_existing_output(
                output_probe=output_probe,
                output_analysis=output_analysis,
                sample_rate=args.sample_rate,
                bit_depth=args.bit_depth,
                target_lufs=args.target_lufs,
                true_peak_dbtp=args.true_peak_dbtp,
                loudness_tolerance_lu=args.loudness_tolerance_lu,
                true_peak_tolerance_db=args.true_peak_tolerance_db,
            )
            input_stat_after = stat_identity(task.input_path)
            if input_stat_before != input_stat_after:
                raise RuntimeError(
                    "Source stat changed while validating an existing output"
                )
            return {
                **base,
                "status": (
                    "skipped_existing_with_warning"
                    if warnings
                    else "skipped_existing"
                ),
                "warnings": warnings,
                "input_sha256": sha256(task.input_path),
                "output_sha256": sha256(task.output_path),
                "input_probe": input_probe,
                "output_probe": output_probe,
                "output_loudness_analysis": output_analysis,
                "input_stat_after": input_stat_after,
                "input_unchanged": input_stat_before == input_stat_after,
                "elapsed_sec": time.perf_counter() - started,
            }
        input_probe = probe_audio(task.input_path, args.ffprobe)
        first_pass = loudnorm_analysis(
            task.input_path,
            ffmpeg=args.ffmpeg,
            sample_rate=args.sample_rate,
            target_lufs=args.target_lufs,
            true_peak_dbtp=normalization_true_peak,
            target_lra=args.target_lra,
        )
        second_pass, normalization_mode = normalize_audio(
            task.input_path,
            task.output_path,
            first_pass,
            ffmpeg=args.ffmpeg,
            sample_rate=args.sample_rate,
            bit_depth=args.bit_depth,
            target_lufs=args.target_lufs,
            true_peak_dbtp=normalization_true_peak,
            target_lra=args.target_lra,
        )
        output_probe = probe_audio(task.output_path, args.ffprobe)
        output_analysis = loudnorm_analysis(
            task.output_path,
            ffmpeg=args.ffmpeg,
            sample_rate=args.sample_rate,
            target_lufs=args.target_lufs,
            true_peak_dbtp=normalization_true_peak,
            target_lra=args.target_lra,
        )
        measured_lufs = numeric(output_analysis.get("input_i"))
        measured_true_peak = numeric(output_analysis.get("input_tp"))
        attenuation_candidates = [0.0]
        if (
            math.isfinite(measured_lufs)
            and measured_lufs
            > args.target_lufs + args.loudness_tolerance_lu
        ):
            attenuation_candidates.append(args.target_lufs - measured_lufs)
        peak_guard_target = (
            args.true_peak_dbtp - args.true_peak_safety_margin_db
        )
        if (
            math.isfinite(measured_true_peak)
            and measured_true_peak > args.true_peak_dbtp
        ):
            attenuation_candidates.append(
                peak_guard_target - measured_true_peak
            )
        post_attenuation_db = min(attenuation_candidates)
        if post_attenuation_db < -0.001:
            attenuate_audio(
                task.output_path,
                gain_db=post_attenuation_db,
                ffmpeg=args.ffmpeg,
                sample_rate=args.sample_rate,
                bit_depth=args.bit_depth,
            )
            output_probe = probe_audio(task.output_path, args.ffprobe)
            output_analysis = loudnorm_analysis(
                task.output_path,
                ffmpeg=args.ffmpeg,
                sample_rate=args.sample_rate,
                target_lufs=args.target_lufs,
                true_peak_dbtp=normalization_true_peak,
                target_lra=args.target_lra,
            )
        warnings = validate_output(
            output_probe=output_probe,
            input_probe=input_probe,
            second_pass=second_pass,
            output_analysis=output_analysis,
            sample_rate=args.sample_rate,
            bit_depth=args.bit_depth,
            target_lufs=args.target_lufs,
            true_peak_dbtp=args.true_peak_dbtp,
            loudness_tolerance_lu=args.loudness_tolerance_lu,
            true_peak_tolerance_db=args.true_peak_tolerance_db,
        )
        input_stat_after = stat_identity(task.input_path)
        input_unchanged = input_stat_before == input_stat_after
        if not input_unchanged:
            raise RuntimeError("Source stat changed during normalization")
        return {
            **base,
            "status": "normalized_with_warning" if warnings else "normalized",
            "normalization_mode": normalization_mode,
            "post_attenuation_db": post_attenuation_db,
            "warnings": warnings,
            "input_sha256": sha256(task.input_path),
            "output_sha256": sha256(task.output_path),
            "input_bytes": task.input_path.stat().st_size,
            "output_bytes": task.output_path.stat().st_size,
            "input_probe": input_probe,
            "output_probe": output_probe,
            "input_stat_after": input_stat_after,
            "input_unchanged": input_unchanged,
            "first_pass_loudnorm": first_pass,
            "second_pass_loudnorm": second_pass,
            "output_loudness_analysis": output_analysis,
            "elapsed_sec": time.perf_counter() - started,
        }
    except Exception as exc:
        return {
            **base,
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "elapsed_sec": time.perf_counter() - started,
        }


def tool_version(executable: str) -> str:
    completed = run_command([executable, "-version"])
    text = completed.stdout or completed.stderr
    return text.splitlines()[0] if text else "unknown"


def snapshot_sources(sources: list[Source]) -> list[dict[str, Any]]:
    snapshots = []
    for source in sources:
        if not source.root.is_dir():
            snapshots.append(
                {
                    "name": source.name,
                    "status": "missing",
                    "count": 0,
                    "relative_path_set_sha256": None,
                }
            )
            continue
        paths = discover_audio_paths(source)
        snapshots.append(
            {
                "name": source.name,
                "status": "ready",
                "count": len(paths),
                "relative_path_set_sha256": relative_path_set_sha256(
                    source.root, paths
                ),
            }
        )
    return snapshots


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be positive")
    if args.sample_rate < 8_000:
        raise ValueError("--sample-rate is implausibly low")
    if args.true_peak_safety_margin_db < 0:
        raise ValueError("--true-peak-safety-margin-db must be non-negative")
    if args.limit_per_source is not None and args.limit_per_source < 1:
        raise ValueError("--limit-per-source must be positive")

    project_root = args.project_root.expanduser().resolve()
    output_root = args.output_root.expanduser()
    if not output_root.is_absolute():
        output_root = project_root / output_root
    output_root = output_root.resolve()
    args.ffmpeg = require_tool(args.ffmpeg)
    args.ffprobe = require_tool(args.ffprobe)
    sources = load_sources(args, project_root)
    validate_path_separation(sources, output_root)
    tasks, source_summaries = discover_tasks(
        sources,
        output_root,
        limit_per_source=args.limit_per_source,
        allow_missing_sources=args.allow_missing_sources,
        allow_count_mismatch=args.allow_count_mismatch,
    )

    protocol = {
        "schema": "musiclayout_audio_normalization_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project_root),
        "output_root": str(output_root),
        "source_policy": "read_only_non_destructive",
        "audio_contract": {
            "container": "wav",
            "codec": codec_for_bit_depth(args.bit_depth),
            "channels": 1,
            "channel_layout": "mono",
            "sample_rate_hz": args.sample_rate,
            "bit_depth": args.bit_depth,
            "loudness_standard": "EBU R128 via FFmpeg loudnorm two-pass",
            "integrated_loudness_lufs": args.target_lufs,
            "true_peak_ceiling_dbtp": args.true_peak_dbtp,
            "loudnorm_true_peak_target_dbtp": (
                args.true_peak_dbtp - args.true_peak_safety_margin_db
            ),
            "true_peak_safety_margin_db": args.true_peak_safety_margin_db,
            "loudness_range_lu": args.target_lra,
            "resampler": "soxr",
            "resampler_precision": 28,
            "metadata": "stripped",
        },
        "validation": {
            "loudness_tolerance_lu": args.loudness_tolerance_lu,
            "true_peak_tolerance_db": args.true_peak_tolerance_db,
            "duration_tolerance_sec": f"max(0.05, 2/{args.sample_rate})",
        },
        "tools": {
            "ffmpeg": tool_version(args.ffmpeg),
            "ffprobe": tool_version(args.ffprobe),
        },
        "sources": source_summaries,
        "task_count": len(tasks),
        "workers": args.workers,
        "dry_run": args.dry_run,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    atomic_write_text(output_root / "protocol.json", stable_json(protocol))
    print(
        f"NORMALIZATION_PLAN sources={len(source_summaries)} "
        f"tasks={len(tasks)} output={output_root}",
        flush=True,
    )
    if args.dry_run:
        return

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(process_task, task, args) for task in tasks]
        for completed_count, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            results.append(result)
            if (
                completed_count == 1
                or completed_count % 25 == 0
                or completed_count == len(tasks)
            ):
                failures = sum(row["status"] == "failed" for row in results)
                print(
                    f"NORMALIZATION_PROGRESS {completed_count}/{len(tasks)} "
                    f"failures={failures}",
                    flush=True,
                )

    results.sort(key=lambda row: (row["source"], row["relative_path"]))
    manifest_text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        for row in results
    )
    atomic_write_text(output_root / "manifest.jsonl", manifest_text)
    status_counts: dict[str, int] = {}
    for row in results:
        status_counts[row["status"]] = status_counts.get(row["status"], 0) + 1
    snapshots_after = snapshot_sources(sources)
    before_by_name = {
        row["name"]: row
        for row in source_summaries
    }
    source_set_changes = []
    for after in snapshots_after:
        before = before_by_name[after["name"]]
        before_count = int(before.get("discovered", 0))
        before_sha256 = before.get("relative_path_set_sha256")
        if (
            before_count != after["count"]
            or before_sha256 != after["relative_path_set_sha256"]
        ):
            source_set_changes.append(
                {
                    "name": after["name"],
                    "before_count": before_count,
                    "after_count": after["count"],
                    "before_relative_path_set_sha256": before_sha256,
                    "after_relative_path_set_sha256": after[
                        "relative_path_set_sha256"
                    ],
                }
            )
    summary = {
        "schema": "musiclayout_audio_normalization_summary_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_root": str(output_root),
        "task_count": len(tasks),
        "status_counts": status_counts,
        "manifest_sha256": hashlib.sha256(manifest_text.encode("utf-8")).hexdigest(),
        "source_snapshots_after_run": snapshots_after,
        "source_set_unchanged": not source_set_changes,
        "source_set_changes": source_set_changes,
    }
    atomic_write_text(output_root / "summary.json", stable_json(summary))
    print(stable_json(summary), end="", flush=True)
    if status_counts.get("failed", 0):
        raise SystemExit(1)
    if source_set_changes and not args.allow_source_set_change:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
