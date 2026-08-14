"""
Training entry point for ACE-Step MusicLayoutLM.

Single-process example:
    python -m musiclayout.run_training \
        --config configs/train_9_1_6gpu.yaml \
        --device cuda

FSDP example:
    torchrun --nproc_per_node=6 -m musiclayout.run_training \
        --config configs/train_9_1_6gpu.yaml \
        --device cuda --fsdp on

Paper correspondence — ``Training Strategy`` (§Methodology) and
``Implementation Details`` (§Experiments): validates the c/l/a artifact, then
runs Stage 1 followed by mixed Stage 2. Its guards preserve the reported FP32
parameters with BF16 FSDP computation and prevent objective-changing inputs.
"""

from __future__ import annotations

import argparse
import json
import logging
import random

import torch
import yaml
from transformers import AutoTokenizer

from musiclayout.prepare_training_data import (
    normalize_audio_codes,
    summarize_training_jsonl_diagnostics,
)
from musiclayout.format_chat import build_training_features
from musiclayout.fsdp_utils import (
    barrier,
    cleanup_distributed,
    resolve_fsdp_enabled,
    setup_distributed,
    wrap_model_for_fsdp,
)
from musiclayout.layout_lm import MusicLayoutLM, PLAN_SPECIAL_TOKENS
from musiclayout.trainer import (
    MultiStageTrainer,
    _resolve_stage_fsdp_config,
)

logger = logging.getLogger(__name__)


def _seed_everything(seed: int) -> None:
    """Seed all RNGs used by the released training path before model creation."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def _top_counts_text(counts: dict, *, limit: int = 8) -> str:
    ordered = sorted(counts.items(), key=lambda item: (-int(item[1]), str(item[0])))
    return ", ".join(f"{key}={value}" for key, value in ordered[:limit])


def _stage_tasks(config: dict) -> list[str]:
    tasks: list[str] = []
    for stage in config.get("stages", []):
        raw_tasks = stage.get("tasks", [])
        if isinstance(raw_tasks, str):
            raw_tasks = [raw_tasks]
        tasks.extend(str(task) for task in raw_tasks)
    return tasks


def _audio_task_types(tasks: set[str]) -> set[str]:
    return tasks & {"layout2audio", "semantic", "prompt2audio", "uni"}


def _layout_conditioned_task_types(tasks: set[str]) -> set[str]:
    return tasks & {"layout2audio", "semantic", "uni"}


def validate_training_jsonl_for_training(config: dict) -> dict:
    """Fail fast on known-bad layout conditioning distributions."""
    if not bool(config.get("validate_training_jsonl", True)):
        logger.info("Training JSONL validation disabled by config.")
        return {}

    data_path = config.get("training_jsonl")
    if not data_path:
        raise ValueError("training.training_jsonl is required.")

    max_records = config.get("data_guard_max_records")
    if max_records is not None:
        max_records = int(max_records)
        if not bool(config.get("data_guard_allow_sampled_training_jsonl", False)):
            raise ValueError(
                "data_guard_max_records samples the training JSONL guard and can "
                "miss late texture/profile collapse. Remove it for training, or "
                "set data_guard_allow_sampled_training_jsonl only for an "
                "intentional diagnostic sample."
            )
    stats = summarize_training_jsonl_diagnostics(
        data_path,
        max_records=max_records,
    )
    rows = int(stats.get("rows", 0) or 0)
    if rows <= 0:
        raise ValueError(f"Training JSONL has no records: {data_path}")

    texture_total = int(stats.get("texture_total", 0) or 0)
    texture_other_ratio = float(stats.get("texture_other_ratio", 0.0) or 0.0)
    texture_dominant_value = str(stats.get("texture_dominant_value") or "")
    texture_dominant_ratio = float(
        stats.get("texture_dominant_ratio", 0.0) or 0.0
    )
    texture_phrase_total = int(stats.get("texture_phrase_total", 0) or 0)
    texture_phrase_other_ratio = float(
        stats.get("texture_phrase_other_ratio", 0.0) or 0.0
    )
    texture_phrase_dominant_value = str(
        stats.get("texture_phrase_dominant_value") or ""
    )
    texture_phrase_dominant_ratio = float(
        stats.get("texture_phrase_dominant_ratio", 0.0) or 0.0
    )
    program_role_tuples = int(stats.get("program_role_tuples", 0) or 0)
    logger.info(
        "Training JSONL diagnostics: rows=%d schema=%s texture_other_ratio=%.3f "
        "texture_dominant=%s:%.3f texture_phrase_other_ratio=%.3f "
        "texture_phrase_dominant=%s:%.3f textures=[%s] texture_phrases=[%s] "
        "role_first_fields=[%s]",
        rows,
        stats.get("schema_counts", {}),
        texture_other_ratio,
        texture_dominant_value,
        texture_dominant_ratio,
        texture_phrase_other_ratio,
        texture_phrase_dominant_value,
        texture_phrase_dominant_ratio,
        _top_counts_text(stats.get("texture_counts", {})),
        _top_counts_text(stats.get("texture_phrase_counts", {})),
        _top_counts_text(stats.get("role_counts", {})),
    )

    schema_counts = stats.get("schema_counts", {}) or {}
    schema_names = {str(schema) for schema in schema_counts}
    if schema_names != {"musiclayout"}:
        raise ValueError(
            "Training JSONL must contain only MusicLayout records: "
            f"schema_counts={schema_counts}."
        )

    tasks = set(_stage_tasks(config))
    uses_layout_conditioning = bool(_layout_conditioned_task_types(tasks))
    min_texture_fields = int(config.get("data_guard_min_texture_fields", 20))
    max_other_ratio = float(config.get("data_guard_max_texture_other_ratio", 0.90))
    max_dominant_ratio = float(
        config.get("data_guard_max_texture_dominant_ratio", 0.95)
    )
    if (
        uses_layout_conditioning
        and (
            (
                texture_total >= min_texture_fields
                and texture_other_ratio >= max_other_ratio
            )
            or (
                texture_total == 0
                and texture_phrase_total >= min_texture_fields
                and texture_phrase_other_ratio >= max_other_ratio
            )
        )
        and not bool(config.get("data_guard_allow_texture_other_dominance", False))
    ):
        if texture_total:
            texture_source = "texture fields"
            ratio = texture_other_ratio
            counts = stats.get("texture_counts", {})
        else:
            texture_source = "natural-language texture phrases"
            ratio = texture_phrase_other_ratio
            counts = stats.get("texture_phrase_counts", {})
        raise ValueError(
            "Training JSONL appears to have collapsed layout texture conditioning: "
            f"`other` ratio is {ratio:.3f} in {texture_source} "
            f"({counts}) in {data_path}. "
            "This data signature weakens layout2audio conditioning. "
            "Rebuild with --profile-source-jsonl or explicitly set "
            "data_guard_allow_texture_other_dominance for a deliberate ablation."
        )

    if (
        uses_layout_conditioning
        and (
            (
                texture_total >= min_texture_fields
                and texture_dominant_ratio >= max_dominant_ratio
            )
            or (
                texture_total == 0
                and texture_phrase_total >= min_texture_fields
                and texture_phrase_dominant_ratio >= max_dominant_ratio
            )
        )
        and not bool(config.get("data_guard_allow_texture_dominance", False))
        and not (
            bool(config.get("data_guard_allow_texture_other_dominance", False))
            and (
                (texture_total and texture_dominant_value == "other")
                or (
                    not texture_total
                    and texture_phrase_dominant_value == "other"
                )
            )
        )
    ):
        if texture_total:
            texture_source = "texture fields"
            value = texture_dominant_value
            ratio = texture_dominant_ratio
            counts = stats.get("texture_counts", {})
        else:
            texture_source = "natural-language texture phrases"
            value = texture_phrase_dominant_value
            ratio = texture_phrase_dominant_ratio
            counts = stats.get("texture_phrase_counts", {})
        raise ValueError(
            "Training JSONL appears to have collapsed layout texture conditioning: "
            f"`{value}` ratio is {ratio:.3f} in {texture_source} "
            f"({counts}) in {data_path}. "
            "This data signature weakens layout2audio conditioning. "
            "Rebuild from clean layout rows, use --profile-source-jsonl, or explicitly "
            "set data_guard_allow_texture_dominance for a deliberate ablation."
        )

    if program_role_tuples > 0:
        raise ValueError(
            "Training data contains exact MIDI program role tuples "
            f"({program_role_tuples} tuples) in {data_path}. "
            "MusicLayout expects normalized instrument categories."
        )

    return stats


def _first_true_index(mask) -> int:
    indices = mask.nonzero(as_tuple=False)
    return int(indices[0].item()) if indices.numel() else int(mask.numel())


def summarize_audio_supervision_diagnostics(
    path: str,
    tokenizer,
    *,
    max_seq_len: int,
    task_type: str = "layout2audio",
    max_records: int | None = None,
    audio_tokenization_sample_codes: int = 128,
) -> dict:
    """Tokenize audio-task rows and summarize surviving audio supervision."""
    rows = 0
    audio_rows = 0
    zero_audio_label_rows = 0
    truncated_audio_rows = 0
    low_audio_label_rows = 0
    label_audio_mask_mismatch_rows = 0
    total_audio_codes = 0
    total_retained_audio_tokens = 0
    min_audio_mask_count: int | None = None
    max_audio_mask_count = 0
    max_audio_start_idx = 0
    tokenization_failures: list[dict] = []
    sampled_codes = 0

    with open(path) as f:
        for index, line in enumerate(f):
            if max_records is not None and index >= max_records:
                break
            if not line.strip():
                continue
            rows += 1
            record = json.loads(line)
            codes = normalize_audio_codes(
                record.get("audio_codes") or [],
                song_id=str(record.get("song_id") or f"row_{index}"),
            )
            if not codes:
                continue
            audio_rows += 1

            if sampled_codes < audio_tokenization_sample_codes:
                for code in codes[: max(0, audio_tokenization_sample_codes - sampled_codes)]:
                    token_text = f"<|audio_code_{int(code)}|>"
                    token_ids = tokenizer.encode(token_text, add_special_tokens=False)
                    sampled_codes += 1
                    if len(token_ids) != 1:
                        tokenization_failures.append(
                            {
                                "song_id": record.get("song_id"),
                                "code": int(code),
                                "token_count": len(token_ids),
                            }
                        )
                    if sampled_codes >= audio_tokenization_sample_codes:
                        break

            features = build_training_features(
                record=record,
                tokenizer=tokenizer,
                task_type=task_type,
                max_seq_len=int(max_seq_len),
            )
            audio_mask_count = int(features["audio_mask"].sum().item())
            label_count = int((features["labels"] != -100).sum().item())
            audio_start_idx = _first_true_index(features["audio_mask"])

            total_audio_codes += len(codes)
            total_retained_audio_tokens += audio_mask_count
            min_audio_mask_count = (
                audio_mask_count
                if min_audio_mask_count is None
                else min(min_audio_mask_count, audio_mask_count)
            )
            max_audio_mask_count = max(max_audio_mask_count, audio_mask_count)
            max_audio_start_idx = max(max_audio_start_idx, audio_start_idx)
            zero_audio_label_rows += int(label_count == 0)
            truncated_audio_rows += int(audio_mask_count < len(codes))
            label_audio_mask_mismatch_rows += int(label_count != audio_mask_count)
            low_audio_label_rows += int(audio_mask_count < 1)

    return {
        "path": path,
        "rows": rows,
        "audio_rows": audio_rows,
        "zero_audio_label_rows": zero_audio_label_rows,
        "truncated_audio_rows": truncated_audio_rows,
        "truncated_audio_row_rate": (
            truncated_audio_rows / audio_rows if audio_rows else 0.0
        ),
        "low_audio_label_rows": low_audio_label_rows,
        "label_audio_mask_mismatch_rows": label_audio_mask_mismatch_rows,
        "total_audio_codes": total_audio_codes,
        "total_retained_audio_tokens": total_retained_audio_tokens,
        "retained_audio_token_rate": (
            total_retained_audio_tokens / total_audio_codes
            if total_audio_codes
            else 0.0
        ),
        "min_audio_mask_count": min_audio_mask_count or 0,
        "max_audio_mask_count": max_audio_mask_count,
        "max_audio_start_idx": max_audio_start_idx,
        "audio_tokenization_failures": tokenization_failures[:20],
        "audio_tokenization_failure_count": len(tokenization_failures),
        "max_seq_len": int(max_seq_len),
        "max_records": max_records,
        "task_type": task_type,
    }


def validate_audio_supervision_for_training(config: dict, tokenizer) -> dict:
    """Fail fast when layout2audio labels are absent or tokenized incorrectly."""
    tasks = set(_stage_tasks(config))
    audio_tasks = _audio_task_types(tasks)
    if not audio_tasks:
        return {}
    if not bool(config.get("data_guard_check_audio_supervision", True)):
        logger.info("Audio supervision validation disabled by config.")
        return {}

    data_path = config.get("training_jsonl")
    if not data_path:
        raise ValueError("training.training_jsonl is required.")
    max_records = config.get("data_guard_audio_supervision_max_records")
    if max_records is not None:
        max_records = int(max_records)
        if not bool(config.get("data_guard_allow_sampled_audio_supervision", False)):
            raise ValueError(
                "data_guard_audio_supervision_max_records samples the audio "
                "supervision guard and can miss late zero-label rows. Remove it "
                "for training, or set data_guard_allow_sampled_audio_supervision "
                "only for an intentional diagnostic sample."
            )
    guard_task_type = str(
        config.get(
            "data_guard_audio_supervision_task_type",
            "prompt2audio" if audio_tasks == {"prompt2audio"} else "layout2audio",
        )
    )
    stats = summarize_audio_supervision_diagnostics(
        data_path,
        tokenizer,
        max_seq_len=int(config.get("max_seq_len", 4096)),
        task_type=guard_task_type,
        max_records=max_records,
        audio_tokenization_sample_codes=int(
            config.get("data_guard_audio_tokenization_sample_codes", 128)
        ),
    )
    logger.info(
        "Audio supervision diagnostics (%s): rows=%d audio_rows=%d zero_rows=%d "
        "truncated_rows=%d retained_rate=%.3f min_audio_tokens=%d "
        "max_audio_tokens=%d max_audio_start_idx=%d tokenization_failures=%d",
        stats["task_type"],
        stats["rows"],
        stats["audio_rows"],
        stats["zero_audio_label_rows"],
        stats["truncated_audio_rows"],
        stats["retained_audio_token_rate"],
        stats["min_audio_mask_count"],
        stats["max_audio_mask_count"],
        stats["max_audio_start_idx"],
        stats["audio_tokenization_failure_count"],
    )

    if stats["audio_rows"] <= 0:
        raise ValueError(f"Training JSONL has no rows with audio_codes: {data_path}")
    if stats["audio_tokenization_failure_count"] and not bool(
        config.get("data_guard_allow_audio_tokenization_failures", False)
    ):
        raise ValueError(
            "Audio code tokens are not single tokenizer tokens for the training "
            f"tokenizer: {stats['audio_tokenization_failures']}. "
            f"This would corrupt {guard_task_type} labels."
        )
    max_zero_rows = int(config.get("data_guard_max_zero_audio_label_rows", 0))
    if stats["zero_audio_label_rows"] > max_zero_rows:
        raise ValueError(
            f"Training JSONL has rows with zero surviving {guard_task_type} labels after "
            f"max_seq_len={stats['max_seq_len']}: "
            f"{stats['zero_audio_label_rows']} rows in {data_path}. "
            "Reduce layout prefix length, increase max_seq_len, or filter those rows."
        )
    if stats["label_audio_mask_mismatch_rows"] > 0:
        raise ValueError(
            f"Internal label/audio-mask mismatch while formatting {guard_task_type} rows: "
            f"{stats['label_audio_mask_mismatch_rows']} rows in {data_path}."
        )
    min_retained_rate = config.get("data_guard_min_retained_audio_token_rate")
    if min_retained_rate is not None and stats["retained_audio_token_rate"] < float(
        min_retained_rate
    ):
        raise ValueError(
            "Too much audio supervision is truncated under max_seq_len: "
            f"retained_rate={stats['retained_audio_token_rate']:.3f}, "
            f"required={float(min_retained_rate):.3f}."
        )
    return stats


def _load_tokenizer_for_data_guard(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.add_special_tokens({"additional_special_tokens": PLAN_SPECIAL_TOKENS})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def validate_fsdp_vocab_mask_config(config: dict, fsdp_enabled: bool) -> None:
    """Reject sharded vocab parameters when Stage 1 relies on row masks."""
    if not fsdp_enabled:
        return
    uses_stage1_row_masks = any(
        str(stage.get("tuning_mode")) == "stage1"
        and bool(stage.get("stage1_mask_old_vocab_rows", True))
        and (
            bool(stage.get("stage1_train_embeddings", True))
            or bool(stage.get("stage1_train_lm_head", True))
        )
        for stage in config.get("stages", [])
    )
    replicate_vocab = bool(
        config.get("fsdp", {}).get("replicate_vocab_parameters", False)
    )
    if uses_stage1_row_masks and not replicate_vocab:
        raise ValueError(
            "FSDP Stage-1 row masking requires "
            "training.fsdp.replicate_vocab_parameters=true. Sharded vocabulary "
            "parameters do not preserve global vocabulary-row boundaries."
        )


def resolve_model_dtypes(model_config: dict) -> tuple[torch.dtype, torch.dtype]:
    """Resolve compute and optimizer-parameter dtypes independently."""
    compute_dtype = _parse_dtype(model_config.get("dtype", "float32"))
    parameter_dtype = _parse_dtype(
        model_config.get("parameter_dtype", model_config.get("dtype", "float32"))
    )
    return compute_dtype, parameter_dtype


def validate_optimizer_parameter_dtype(
    model_config: dict,
    training_config: dict,
) -> None:
    """Enforce FP32 AdamW parameters when a config requests the safety guard."""
    if not bool(training_config.get("require_fp32_optimizer_parameters", False)):
        return
    has_broad_training = any(
        str(stage.get("tuning_mode")) in {"stage2", "stage3"}
        for stage in training_config.get("stages", [])
    )
    if not has_broad_training:
        return
    _, parameter_dtype = resolve_model_dtypes(model_config)
    if parameter_dtype != torch.float32:
        raise ValueError(
            "Stage 2/3 requires model.parameter_dtype=float32 when "
            "training.require_fp32_optimizer_parameters=true. AdamW states use "
            "the parameter dtype, and low learning rates can round BF16 updates "
            "to zero."
        )


def main():
    parser = argparse.ArgumentParser(description="Train ACE-Step MusicLayoutLM")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--device", default="cpu", help="Device (cpu/cuda/mps)")
    parser.add_argument("--resume-from", default=None, help="Path to checkpoint to resume from")
    parser.add_argument(
        "--fsdp",
        choices=["auto", "on", "off"],
        default="auto",
        help="Use FSDP. auto enables it for torchrun unless training.fsdp.enabled is set.",
    )
    args = parser.parse_args()

    dist_ctx = setup_distributed(args.device)
    logging.basicConfig(
        level=logging.INFO if dist_ctx.is_main_process else logging.WARNING,
        format=f"%(asctime)s %(levelname)s [rank={dist_ctx.rank}] [%(name)s] %(message)s",
    )

    try:
        with open(args.config) as f:
            config = yaml.safe_load(f)

        model_config = config.get("model", {})
        training_config = config.get("training", {})
        data_config = config.get("data", {})

        seed = int(training_config.get("seed", 42))
        _seed_everything(seed)
        logger.info("Using training RNG seed: %d", seed)

        training_config["training_jsonl"] = data_config.get(
            "training_jsonl", "data/acestep_training_9_1_stage1safe.jsonl"
        )
        training_config["max_seq_len"] = model_config.get("max_seq_len", 4096)
        if dist_ctx.is_main_process:
            validate_training_jsonl_for_training(training_config)
            tokenizer_path = args.resume_from or model_config.get(
                "base_model", "checkpoints/acestep-5Hz-lm-1.7B"
            )
            guard_tokenizer = _load_tokenizer_for_data_guard(tokenizer_path)
            validate_audio_supervision_for_training(training_config, guard_tokenizer)
        barrier()

        fsdp_enabled = resolve_fsdp_enabled(args.fsdp, training_config, dist_ctx.distributed)
        if fsdp_enabled and not dist_ctx.distributed:
            raise ValueError("FSDP requires torchrun with WORLD_SIZE > 1.")
        if dist_ctx.distributed and not fsdp_enabled:
            raise ValueError("Distributed torchrun training currently requires FSDP.")
        validate_fsdp_vocab_mask_config(training_config, fsdp_enabled)
        validate_optimizer_parameter_dtype(model_config, training_config)
        compute_dtype, parameter_dtype = resolve_model_dtypes(model_config)
        training_config["compute_dtype"] = compute_dtype
        training_config["parameter_dtype"] = parameter_dtype
        logger.info(
            "Model dtypes: parameter_dtype=%s compute_dtype=%s",
            parameter_dtype,
            compute_dtype,
        )

        if args.resume_from:
            logger.info("Resuming from checkpoint: %s", args.resume_from)
            model = MusicLayoutLM.from_pretrained(
                args.resume_from,
                torch_dtype=parameter_dtype,
            )
        else:
            base_model = model_config.get("base_model", "checkpoints/acestep-5Hz-lm-1.7B")
            logger.info("Loading base model: %s", base_model)
            model = MusicLayoutLM(
                model_name_or_path=base_model,
                torch_dtype=parameter_dtype,
                device_map=None,
            )

        if fsdp_enabled:
            stages = training_config.get("stages", [])
            initial_stage_config = stages[0] if stages else {}
            wrap_model_for_fsdp(
                model,
                device=dist_ctx.device,
                dtype=compute_dtype,
                fsdp_config=_resolve_stage_fsdp_config(
                    initial_stage_config,
                    training_config,
                ),
            )
        else:
            model.to(dist_ctx.device)

        trainer = MultiStageTrainer(
            model=model,
            config=training_config,
            device=str(dist_ctx.device),
            distributed=dist_ctx.distributed,
            rank=dist_ctx.rank,
            world_size=dist_ctx.world_size,
            is_main_process=dist_ctx.is_main_process,
            fsdp_enabled=fsdp_enabled,
        )

        trainer.train_all_stages()

        logger.info("Running final evaluation...")
        final_eval_tasks = ["plan", "layout2audio", "uni"]
        configured_tasks = _stage_tasks(training_config)
        if "prompt2audio" in configured_tasks:
            final_eval_tasks = ["prompt2audio"]
        for task in final_eval_tasks:
            try:
                eval_zero_gen = bool(training_config.get("eval_zero_gen", False))
                if eval_zero_gen and task in {"plan", "layout2audio"}:
                    results = trainer.evaluate_zero_generation(
                        split="dev",
                        task_type=task,
                        stage_config={
                            key: value
                            for key, value in training_config.items()
                            if key.startswith("eval_zero_gen")
                            or key in {
                                "eval_enforce_schema_layout",
                                "training_jsonl",
                            }
                        },
                    )
                else:
                    results = trainer.evaluate(split="dev", task_type=task)
                if dist_ctx.is_main_process:
                    logger.info("  %s: %s", task, results)
            except Exception as e:
                if dist_ctx.is_main_process:
                    logger.warning("  %s eval failed: %s", task, e)
    finally:
        cleanup_distributed()


def _parse_dtype(dtype_str: str) -> torch.dtype:
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    return mapping.get(dtype_str, torch.float32)


if __name__ == "__main__":
    main()
