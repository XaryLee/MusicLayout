"""Compute window-averaged CLAPScore for the paper's text-consistency metric.

Paper correspondence — §Experiments ``Evaluation Metrics``: full clips are
split into fixed 10-second windows; only the final partial window is zero-padded
and per-window audio/text similarities are averaged per clip. This prevents a
long clip from receiving an arbitrary single-window score.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

import numpy as np


LOGGER = logging.getLogger(__name__)


DEFAULT_AUDIO_FIELDS = (
    "audio_path",
    "wav_path",
    "path",
    "file",
    "music_path",
    "generated_audio",
    "output_audio",
)
DEFAULT_TEXT_FIELDS = (
    "text",
    "caption",
    "prompt",
    "input_text",
    "conditioning_text",
)
AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
CLAP_SAMPLE_RATE = 48_000


def _read_json(path: Path) -> Any:
    with path.open() as f:
        return json.load(f)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object.")
            rows.append(row)
    return rows


def _coerce_manifest_rows(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    if not isinstance(data, dict):
        raise ValueError("JSON manifest must be an object or a list of objects.")
    for key in ("rows", "items", "examples", "records", "samples"):
        value = data.get(key)
        if isinstance(value, list):
            return [row for row in value if isinstance(row, dict)]
    cases = data.get("cases")
    if isinstance(cases, list):
        return [row for row in cases if isinstance(row, dict)]
    return [data]


def _first_field(row: dict[str, Any], fields: tuple[str, ...]) -> str | None:
    for field in fields:
        value = row.get(field)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return text
    return None


def _load_adjacent_text(audio_path: Path) -> str | None:
    for name in ("generation.json", "metadata.json", "result.json"):
        path = audio_path.parent / name
        if not path.exists():
            continue
        try:
            data = _read_json(path)
        except Exception as exc:
            LOGGER.warning("Could not read %s: %s", path, exc)
            continue
        if isinstance(data, dict):
            text = _first_field(data, DEFAULT_TEXT_FIELDS)
            if text:
                return text
    prompt_path = audio_path.parent / "prompt.txt"
    if prompt_path.exists():
        text = prompt_path.read_text().strip()
        if text:
            return text
    return None


def _resolve_audio_path(value: str, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path


def _manifest_examples(
    manifest: Path,
    *,
    audio_field: str | None,
    text_field: str | None,
) -> list[dict[str, str]]:
    base_dir = manifest.parent
    rows = _read_jsonl(manifest) if manifest.suffix == ".jsonl" else _coerce_manifest_rows(_read_json(manifest))
    examples: list[dict[str, str]] = []
    audio_fields = (audio_field,) if audio_field else DEFAULT_AUDIO_FIELDS
    text_fields = (text_field,) if text_field else DEFAULT_TEXT_FIELDS
    for index, row in enumerate(rows):
        audio_value = _first_field(row, audio_fields)
        if audio_value is None:
            raise ValueError(f"Manifest row {index} does not contain an audio path field.")
        audio_path = _resolve_audio_path(audio_value, base_dir)
        text = _first_field(row, text_fields)
        if text is None:
            text = _load_adjacent_text(audio_path)
        if text is None:
            raise ValueError(f"Manifest row {index} has no text/caption field.")
        examples.append({"audio_path": str(audio_path), "text": text})
    return examples


def _direct_examples(args: argparse.Namespace) -> list[dict[str, str]]:
    examples: list[dict[str, str]] = []
    for audio_path, text in zip(args.audio, args.text, strict=True):
        examples.append({"audio_path": str(Path(audio_path).expanduser()), "text": text})
    return examples


def _audio_dir_examples(args: argparse.Namespace) -> list[dict[str, str]]:
    audio_dir = Path(args.audio_dir).expanduser()
    audio_paths = sorted(path for path in audio_dir.rglob("*") if path.suffix.lower() in AUDIO_SUFFIXES)
    if not audio_paths:
        raise ValueError(f"No audio files found under {audio_dir}.")
    if args.text:
        if len(args.text) == 1:
            return [{"audio_path": str(path), "text": args.text[0]} for path in audio_paths]
        if len(args.text) != len(audio_paths):
            raise ValueError("--audio-dir with multiple --text values requires one text per audio file.")
        return [
            {"audio_path": str(path), "text": text}
            for path, text in zip(audio_paths, args.text, strict=True)
        ]

    examples: list[dict[str, str]] = []
    for audio_path in audio_paths:
        text = _load_adjacent_text(audio_path)
        if text is None:
            raise ValueError(
                f"No adjacent generation.json/metadata.json/result.json/prompt.txt text for {audio_path}."
            )
        examples.append({"audio_path": str(audio_path), "text": text})
    return examples


def _load_model(args: argparse.Namespace):
    try:
        import laion_clap
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing dependency 'laion_clap'. Install LAION CLAP first, for example: "
            "pip install laion-clap"
        ) from exc

    model = laion_clap.CLAP_Module(
        enable_fusion=bool(args.enable_fusion),
        device=args.device,
        amodel=args.amodel,
    )
    checkpoint = args.checkpoint or os.environ.get("LAION_CLAP_CHECKPOINT")
    args.resolved_checkpoint = checkpoint
    if checkpoint:
        model.load_ckpt(str(checkpoint))
    else:
        model.load_ckpt()
    return model


def _l2_normalize(array: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(array, axis=-1, keepdims=True)
    denom = np.maximum(denom, 1e-12)
    return array / denom


def _score_batch(model: Any, examples: list[dict[str, str]]) -> list[dict[str, Any]]:
    audio_paths = [example["audio_path"] for example in examples]
    texts = [example["text"] for example in examples]
    audio_embeddings = model.get_audio_embedding_from_filelist(x=audio_paths, use_tensor=False)
    text_embeddings = model.get_text_embedding(texts, use_tensor=False)
    audio_array = _l2_normalize(np.asarray(audio_embeddings, dtype=np.float32))
    text_array = _l2_normalize(np.asarray(text_embeddings, dtype=np.float32))
    scores = np.sum(audio_array * text_array, axis=-1)
    rows: list[dict[str, Any]] = []
    for example, score in zip(examples, scores.tolist(), strict=True):
        rows.append(
            {
                "audio_path": example["audio_path"],
                "text": example["text"],
                "clap_score": float(score),
            }
        )
    return rows


def _window_starts(num_samples: int, window_samples: int, hop_samples: int) -> list[int]:
    if num_samples <= 0:
        raise ValueError("Audio must contain at least one sample.")
    if window_samples <= 0 or hop_samples <= 0:
        raise ValueError("Window and hop sizes must be positive.")
    return list(range(0, num_samples, hop_samples))


def _fixed_windows(
    waveform: np.ndarray,
    *,
    window_samples: int,
    hop_samples: int,
) -> list[np.ndarray]:
    waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
    windows: list[np.ndarray] = []
    for start in _window_starts(waveform.size, window_samples, hop_samples):
        window = waveform[start : start + window_samples]
        if window.size < window_samples:
            window = np.pad(window, (0, window_samples - window.size))
        windows.append(np.asarray(window, dtype=np.float32))
    return windows


def _score_deterministic_windows(
    model: Any,
    examples: list[dict[str, str]],
    *,
    window_seconds: float,
    hop_seconds: float,
    batch_size: int,
) -> list[dict[str, Any]]:
    import librosa

    window_samples = int(round(window_seconds * CLAP_SAMPLE_RATE))
    hop_samples = int(round(hop_seconds * CLAP_SAMPLE_RATE))
    if window_samples != 480_000:
        raise ValueError(
            "The frozen LAION CLAP protocol requires 10.0-second windows "
            "(480,000 samples at 48 kHz)."
        )
    if batch_size <= 0:
        raise ValueError("--batch-size must be positive.")

    texts = [example["text"] for example in examples]
    text_batches = [
        np.asarray(
            model.get_text_embedding(
                texts[start : start + batch_size], use_tensor=False
            ),
            dtype=np.float32,
        )
        for start in range(0, len(texts), batch_size)
    ]
    text_array = _l2_normalize(np.concatenate(text_batches, axis=0))

    rows: list[dict[str, Any]] = []
    for example, text_embedding in zip(examples, text_array, strict=True):
        waveform, _ = librosa.load(
            example["audio_path"],
            sr=CLAP_SAMPLE_RATE,
            mono=True,
        )
        windows = _fixed_windows(
            waveform,
            window_samples=window_samples,
            hop_samples=hop_samples,
        )
        window_scores: list[float] = []
        for start in range(0, len(windows), batch_size):
            batch = np.stack(windows[start : start + batch_size])
            audio_embeddings = model.get_audio_embedding_from_data(
                x=batch,
                use_tensor=False,
            )
            audio_array = _l2_normalize(
                np.asarray(audio_embeddings, dtype=np.float32)
            )
            window_scores.extend((audio_array @ text_embedding).tolist())
        rows.append(
            {
                "audio_path": example["audio_path"],
                "text": example["text"],
                "clap_score": float(np.mean(window_scores)),
                "window_count": len(window_scores),
                "window_seconds": window_seconds,
                "hop_seconds": hop_seconds,
                "tail_padding": "zero",
                "window_aggregation": "arithmetic_mean_of_cosine_scores",
            }
        )
    return rows


def _summarize(
    rows: list[dict[str, Any]],
    *,
    model_name: str,
    checkpoint: str | None,
    elapsed_seconds: float,
) -> dict[str, Any]:
    scores = np.asarray([row["clap_score"] for row in rows], dtype=np.float64)
    return {
        "metric": "laion_clap_audio_text_cosine",
        "model": model_name,
        "checkpoint": checkpoint,
        "n": int(scores.size),
        "mean": float(scores.mean()) if scores.size else None,
        "std": float(scores.std(ddof=0)) if scores.size else None,
        "min": float(scores.min()) if scores.size else None,
        "max": float(scores.max()) if scores.size else None,
        "total_windows": int(sum(int(row.get("window_count", 1)) for row in rows)),
        "elapsed_seconds": elapsed_seconds,
    }


def _write_outputs(rows: list[dict[str, Any]], summary: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix == ".jsonl":
        with output.open("w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary_path = output.with_suffix(output.suffix + ".summary.json")
    else:
        output.write_text(
            json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False)
        )
        summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute LAION CLAP audio-text cosine scores for generated music."
    )
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--manifest", help="JSON/JSONL manifest with audio path and text fields.")
    input_group.add_argument("--audio-dir", help="Directory of audio files to score.")
    input_group.add_argument("--audio", action="append", default=[], help="Audio file path. Repeatable.")
    parser.add_argument("--text", action="append", default=[], help="Text prompt/caption. Repeatable.")
    parser.add_argument("--audio-field", help="Manifest audio path field name override.")
    parser.add_argument("--text-field", help="Manifest text/caption field name override.")
    parser.add_argument("--output", required=True, help="Output .json or .jsonl path.")
    parser.add_argument("--checkpoint", help="Optional CLAP checkpoint path. Omit to use laion_clap default.")
    parser.add_argument("--amodel", default="HTSAT-base", help="CLAP audio encoder model name.")
    parser.add_argument(
        "--device",
        default=None,
        help="Torch device for CLAP, for example cpu or cuda:0. Default: auto-detect.",
    )
    parser.add_argument("--enable-fusion", action="store_true", help="Enable CLAP fusion model variant.")
    parser.add_argument(
        "--deterministic-windowing",
        action="store_true",
        help=(
            "Score every deterministic fixed window and average window-level "
            "cosines per file instead of using LAION CLAP's random crop."
        ),
    )
    parser.add_argument("--window-seconds", type=float, default=10.0)
    parser.add_argument("--hop-seconds", type=float, default=10.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()
    if args.audio and len(args.audio) != len(args.text):
        parser.error("Direct --audio mode requires exactly one --text per --audio.")
    if args.audio_dir and len(args.text) > 1:
        # Detailed count validation needs the discovered audio list.
        pass
    if not args.audio_dir and not args.manifest and not args.audio:
        parser.error("No inputs provided.")
    return args


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper()),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    if args.manifest:
        examples = _manifest_examples(
            Path(args.manifest).expanduser(),
            audio_field=args.audio_field,
            text_field=args.text_field,
        )
    elif args.audio_dir:
        examples = _audio_dir_examples(args)
    else:
        examples = _direct_examples(args)

    missing = [example["audio_path"] for example in examples if not Path(example["audio_path"]).exists()]
    if missing:
        raise FileNotFoundError(f"Missing audio files: {missing[:5]}")

    LOGGER.info("Loading CLAP model amodel=%s checkpoint=%s", args.amodel, args.checkpoint or "<default>")
    started = time.perf_counter()
    model = _load_model(args)
    LOGGER.info("Scoring %d audio/text pairs", len(examples))
    if args.deterministic_windowing:
        rows = _score_deterministic_windows(
            model,
            examples,
            window_seconds=args.window_seconds,
            hop_seconds=args.hop_seconds,
            batch_size=args.batch_size,
        )
    else:
        rows = _score_batch(model, examples)
    elapsed_seconds = time.perf_counter() - started
    summary = _summarize(
        rows,
        model_name=args.amodel,
        checkpoint=getattr(args, "resolved_checkpoint", args.checkpoint),
        elapsed_seconds=elapsed_seconds,
    )
    summary.update(
        {
            "deterministic_windowing": bool(args.deterministic_windowing),
            "window_seconds": args.window_seconds if args.deterministic_windowing else None,
            "hop_seconds": args.hop_seconds if args.deterministic_windowing else None,
            "batch_size": args.batch_size if args.deterministic_windowing else None,
        }
    )
    _write_outputs(rows, summary, Path(args.output).expanduser())
    LOGGER.info("CLAP mean score: %.6f over %d files", summary["mean"], summary["n"])


if __name__ == "__main__":
    main()
