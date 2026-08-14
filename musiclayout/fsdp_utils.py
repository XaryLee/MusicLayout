"""FSDP helpers for ACE-Step MusicLayoutLM training.

Paper correspondence — §Experiments ``Implementation Details``: the reported
run uses six GPUs, FP32 model/optimizer state, and BF16 FSDP computation.
These helpers distribute the stated objective without altering c/l/a modeling.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import partial
from typing import Optional

import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    BackwardPrefetch,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from musiclayout.layout_lm import MusicLayoutLM

logger = logging.getLogger(__name__)


@dataclass
class DistributedContext:
    distributed: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0


def setup_distributed(requested_device: str) -> DistributedContext:
    """Initialize torch.distributed from torchrun environment variables."""

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1

    if requested_device.startswith("cuda") and torch.cuda.is_available():
        if distributed:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device(requested_device)
    else:
        device = torch.device(requested_device)

    if distributed and not dist.is_initialized():
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend=backend)
        logger.info(
            "Initialized distributed training: backend=%s rank=%d/%d local_rank=%d",
            backend,
            rank,
            world_size,
            local_rank,
        )

    return DistributedContext(
        distributed=distributed,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
    )


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def resolve_fsdp_enabled(mode: str, config: dict, distributed: bool) -> bool:
    """Resolve CLI/config FSDP intent."""

    if mode == "on":
        return True
    if mode == "off":
        return False
    fsdp_config = config.get("fsdp", {})
    if "enabled" in fsdp_config:
        return bool(fsdp_config["enabled"])
    return distributed


def _prepare_replicated_vocab_parameters(
    model: MusicLayoutLM,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> list[torch.nn.Parameter]:
    """Move FSDP-ignored vocabulary tensors to the forward compute dtype."""

    replicated_vocab_parameters = model.vocab_parameters()
    for parameter in replicated_vocab_parameters:
        # Replicated vocab tensors are passed as FSDP ignored_states so Stage-1
        # row masks can operate on global vocabulary rows. Ignored tensors do
        # not receive FSDP mixed-precision casts, so align them with the forward
        # compute dtype here. This keeps global parameter_dtype choices, such as
        # FP32 master params for later broad stages, from leaking into the
        # replicated Stage-1 vocab path.
        parameter.data = parameter.data.to(device=device, dtype=dtype)
    return replicated_vocab_parameters


def wrap_model_for_fsdp(
    model: MusicLayoutLM,
    *,
    device: torch.device,
    dtype: torch.dtype,
    fsdp_config: Optional[dict] = None,
) -> MusicLayoutLM:
    """Wrap the underlying HF causal LM in FSDP and keep MusicLayoutLM intact."""

    fsdp_config = fsdp_config or {}
    if device.type != "cuda":
        raise ValueError("FSDP training for this PoC expects CUDA devices.")

    causal_lm = model.unwrap_causal_lm()
    layer_cls = _infer_decoder_layer_class(causal_lm)
    auto_wrap_policy = None
    if layer_cls is not None and fsdp_config.get("auto_wrap", True):
        auto_wrap_policy = partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls={layer_cls},
        )

    mixed_precision = None
    if fsdp_config.get("mixed_precision", True) and dtype in {
        torch.float16,
        torch.bfloat16,
    }:
        mixed_precision = MixedPrecision(
            param_dtype=dtype,
            reduce_dtype=dtype,
            buffer_dtype=dtype,
        )

    strategy_name = str(fsdp_config.get("sharding_strategy", "full_shard")).lower()
    sharding_strategy = {
        "full_shard": ShardingStrategy.FULL_SHARD,
        "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,
        "no_shard": ShardingStrategy.NO_SHARD,
        "hybrid_shard": ShardingStrategy.HYBRID_SHARD,
    }.get(strategy_name)
    if sharding_strategy is None:
        raise ValueError(f"Unknown FSDP sharding_strategy: {strategy_name!r}")

    replicated_vocab_parameters = []
    if bool(fsdp_config.get("replicate_vocab_parameters", False)):
        replicated_vocab_parameters = _prepare_replicated_vocab_parameters(
            model,
            device=device,
            dtype=dtype,
        )
        if dist.is_initialized():
            for parameter in replicated_vocab_parameters:
                dist.broadcast(parameter.data, src=0)

    model.model = FSDP(
        causal_lm,
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=mixed_precision,
        sharding_strategy=sharding_strategy,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        use_orig_params=bool(fsdp_config.get("use_orig_params", True)),
        limit_all_gathers=bool(fsdp_config.get("limit_all_gathers", True)),
        sync_module_states=bool(fsdp_config.get("sync_module_states", True)),
        device_id=device,
        ignored_states=replicated_vocab_parameters or None,
    )
    model.set_fsdp_replicated_parameters(replicated_vocab_parameters)
    model.fsdp_enabled = True
    logger.info(
        "Wrapped ACE-Step causal LM with FSDP: layer_cls=%s strategy=%s "
        "mixed_precision=%s replicated_vocab_params=%d",
        layer_cls.__name__ if layer_cls else "none",
        strategy_name,
        dtype if mixed_precision else "off",
        len(replicated_vocab_parameters),
    )
    return model


def _infer_decoder_layer_class(causal_lm: torch.nn.Module):
    backbone = getattr(causal_lm, "model", None)
    layers = getattr(backbone, "layers", None)
    if layers:
        return layers[0].__class__
    return None
