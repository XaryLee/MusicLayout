"""
MusicLayoutLM: thin wrapper around Qwen3 AutoModelForCausalLM.

Key responsibilities:
  - Extend tokenizer with plan special tokens (<seg>, <roles>, etc.)
  - Resize model embeddings to accommodate new tokens
  - Stage-based parameter freezing (stage1/stage2/stage3)
  - Gradient masking for stage1 (only train new token rows)

ACE-Step's Qwen3 uses a single lm_head for plan text and audio codes. MusicLayout
therefore extends one vocabulary and trains the corresponding sequence regions.

Paper correspondence — ``Layout-Guided Autoregressive Generation``
(§Methodology): this is the paper's one-model realization. It adds layout
delimiters to ACE-Step and trains one causal LM on the plan and audio regions
of the same sequence; the audio tokenizer and DiT renderer remain frozen.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

# Plan structural tokens (from existing plan_serializer.py)
PLAN_SPECIAL_TOKENS = [
    "<think>",
    "</think>",
    "<layout>",
    "</layout>",
    "<meta>",
    "</meta>",
    "<families>",
    "</families>",
    "<fam>",
    "</fam>",
    "<segments>",
    "</segments>",
    "<seg>",
    "</seg>",
    "<roles>",
    "</roles>",
]


class MusicLayoutLM(nn.Module):
    """Qwen3 wrapper for MusicLayout training.

    Handles tokenizer extension, embedding resizing, and stage-based freezing.
    Forward call delegates directly to the underlying AutoModelForCausalLM.
    """

    def __init__(
        self,
        model_name_or_path: str,
        torch_dtype: torch.dtype = torch.float32,
        device_map: Optional[str] = None,
    ):
        super().__init__()

        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=True,
        )

        # Record original vocab size before extension
        self.old_vocab_size = len(self.tokenizer)

        # Extend tokenizer with plan special tokens
        num_added = self.tokenizer.add_special_tokens(
            {"additional_special_tokens": PLAN_SPECIAL_TOKENS}
        )
        if num_added > 0:
            self.model.resize_token_embeddings(len(self.tokenizer))
            logger.info(
                f"Added {num_added} plan tokens, vocab: {self.old_vocab_size} -> {len(self.tokenizer)}"
            )

        # Ensure pad token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self._grad_hooks_registered = False
        self._grad_hook_handles: List[RemovableHandle] = []
        self._stage1_row_masked_parameters: List[nn.Parameter] = []
        self._fsdp_replicated_parameters: List[nn.Parameter] = []
        self.fsdp_enabled = False

    def unwrap_causal_lm(self) -> nn.Module:
        """Return the underlying AutoModelForCausalLM, unwrapping FSDP if needed."""

        module = self.model
        if module.__class__.__name__ == "FullyShardedDataParallel":
            module = module.module
        return module

    def prepare_trainable(self, stage: str, stage_config: Optional[dict] = None):
        """Configure trainable parameters for the given stage.

        Stage 1 (warm-up): Freeze everything, only train new embedding/lm_head rows
                           for the plan special tokens via gradient masking.
        Stage 2 (broad):   Unfreeze all parameters.
        Stage 3 (unified): Unfreeze all parameters (same as stage2, different LR/task).
        """
        stage_config = stage_config or {}

        # Always clear stale stage1 hooks when entering/re-entering a stage.
        self._clear_grad_masks()

        if stage == "stage1":
            # Freeze everything
            for param in self.model.parameters():
                param.requires_grad = False

            # Stage1 conservative expansion options.
            train_embeddings = stage_config.get("stage1_train_embeddings", True)
            train_lm_head = stage_config.get("stage1_train_lm_head", True)
            unfreeze_last_n_layers = int(
                stage_config.get("stage1_unfreeze_last_n_layers", 0) or 0
            )
            train_final_norm = stage_config.get("stage1_train_final_norm", False)
            mask_old_rows = stage_config.get("stage1_mask_old_vocab_rows", True)
            mask_old_embedding_rows = stage_config.get(
                "stage1_mask_old_embedding_rows", mask_old_rows
            )
            mask_old_lm_head_rows = stage_config.get(
                "stage1_mask_old_lm_head_rows", mask_old_rows
            )
            strict_new_vocab_only = bool(
                stage_config.get("stage1_strict_new_vocab_only", False)
            )
            if strict_new_vocab_only:
                if unfreeze_last_n_layers != 0:
                    raise ValueError(
                        "stage1_strict_new_vocab_only requires "
                        "stage1_unfreeze_last_n_layers=0"
                    )
                if train_final_norm:
                    raise ValueError(
                        "stage1_strict_new_vocab_only requires "
                        "stage1_train_final_norm=false"
                    )
                if train_embeddings and not (
                    mask_old_rows and mask_old_embedding_rows
                ):
                    raise ValueError(
                        "stage1_strict_new_vocab_only requires old embedding "
                        "rows to be masked"
                    )
                if train_lm_head and not (
                    mask_old_rows and mask_old_lm_head_rows
                ):
                    raise ValueError(
                        "stage1_strict_new_vocab_only requires old LM-head "
                        "rows to be masked"
                    )

            causal_lm = self.unwrap_causal_lm()
            backbone = getattr(causal_lm, "model", None)
            if train_embeddings and hasattr(backbone, "embed_tokens"):
                backbone.embed_tokens.weight.requires_grad = True
            if train_lm_head and hasattr(causal_lm, "lm_head"):
                causal_lm.lm_head.weight.requires_grad = True

            # Optionally unfreeze top-N decoder blocks to teach planning behavior
            # beyond only new token rows, while keeping most backbone frozen.
            self._unfreeze_last_n_layers(unfreeze_last_n_layers)

            if train_final_norm and hasattr(backbone, "norm"):
                for p in backbone.norm.parameters():
                    p.requires_grad = True

            # Register gradient hooks to zero out old vocab rows
            if mask_old_rows:
                self._register_grad_masks(
                    mask_embeddings=train_embeddings and mask_old_embedding_rows,
                    mask_lm_head=train_lm_head and mask_old_lm_head_rows,
                )
            if strict_new_vocab_only:
                masked_ids = {
                    id(parameter)
                    for parameter in self._stage1_row_masked_parameters
                }
                unexpected = [
                    parameter
                    for parameter in self.model.parameters()
                    if parameter.requires_grad and id(parameter) not in masked_ids
                ]
                if unexpected:
                    raise ValueError(
                        "stage1_strict_new_vocab_only found trainable parameters "
                        "outside the row-masked vocabulary tensors"
                    )

        elif stage in ("stage2", "stage3"):
            # Unfreeze everything
            for param in self.model.parameters():
                param.requires_grad = True

        else:
            raise ValueError(f"Unknown stage: {stage!r}")

        # Log parameter counts
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        logger.info(f"[{stage}] Trainable: {trainable:,} / {total:,} params")

    def _register_grad_masks(self, mask_embeddings: bool, mask_lm_head: bool):
        """Register gradient hooks to zero out pre-existing vocab rows.

        In stage1, only the newly added plan token rows should receive gradients.
        """
        if self._grad_hooks_registered:
            return

        old_size = self.old_vocab_size

        def mask_old_rows(grad: torch.Tensor) -> torch.Tensor:
            grad = grad.clone()
            grad[:old_size] = 0
            return grad

        causal_lm = self.unwrap_causal_lm()
        backbone = getattr(causal_lm, "model", None)
        parameters: List[nn.Parameter] = []
        if mask_embeddings and hasattr(backbone, "embed_tokens"):
            parameters.append(backbone.embed_tokens.weight)
        if mask_lm_head and hasattr(causal_lm, "lm_head"):
            parameter = causal_lm.lm_head.weight
            if all(parameter is not item for item in parameters):
                parameters.append(parameter)

        for parameter in parameters:
            handle = parameter.register_hook(mask_old_rows)
            self._grad_hook_handles.append(handle)

        self._stage1_row_masked_parameters = parameters
        self._grad_hooks_registered = True
        logger.info(f"Registered gradient masks: zeroing rows 0..{old_size - 1}")

    def stage1_weight_decay_exempt_parameters(self) -> List[nn.Parameter]:
        """Return row-masked tensors that must not receive decoupled weight decay."""
        return [
            parameter
            for parameter in getattr(self, "_stage1_row_masked_parameters", [])
            if parameter.requires_grad
        ]

    def vocab_parameters(self) -> List[nn.Parameter]:
        """Return unique embedding/output vocabulary parameters."""
        causal_lm = self.unwrap_causal_lm()
        backbone = getattr(causal_lm, "model", None)
        parameters: List[nn.Parameter] = []
        if hasattr(backbone, "embed_tokens"):
            parameters.append(backbone.embed_tokens.weight)
        if hasattr(causal_lm, "lm_head"):
            parameter = causal_lm.lm_head.weight
            if all(parameter is not item for item in parameters):
                parameters.append(parameter)
        return parameters

    def set_fsdp_replicated_parameters(
        self, parameters: List[nn.Parameter]
    ) -> None:
        self._fsdp_replicated_parameters = list(parameters)

    def fsdp_replicated_parameters(self) -> List[nn.Parameter]:
        return list(getattr(self, "_fsdp_replicated_parameters", []))

    def _clear_grad_masks(self):
        """Remove previously registered gradient-mask hooks."""
        if not self._grad_hook_handles:
            self._stage1_row_masked_parameters = []
            self._grad_hooks_registered = False
            return

        for handle in self._grad_hook_handles:
            handle.remove()
        self._grad_hook_handles.clear()
        self._stage1_row_masked_parameters.clear()
        self._grad_hooks_registered = False
        logger.info("Removed stage1 gradient-mask hooks")

    def _unfreeze_last_n_layers(self, n_layers: int):
        """Unfreeze the last N transformer blocks if present."""
        if n_layers <= 0:
            return

        causal_lm = self.unwrap_causal_lm()
        backbone = getattr(causal_lm, "model", None)
        layers = None
        if hasattr(backbone, "layers"):
            layers = backbone.layers
        elif hasattr(causal_lm, "transformer") and hasattr(causal_lm.transformer, "h"):
            layers = causal_lm.transformer.h

        if layers is None:
            logger.warning(
                "Unable to locate decoder layers for stage1_unfreeze_last_n_layers"
            )
            return

        n_layers = min(n_layers, len(layers))
        for layer in layers[-n_layers:]:
            for p in layer.parameters():
                p.requires_grad = True
        logger.info(f"Stage1: unfroze last {n_layers} decoder layers")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ):
        """Forward pass delegating to the underlying model.

        Returns:
            CausalLMOutputWithPast with .loss computed from labels.
        """
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )

    def save_pretrained(self, save_path: str):
        """Save model and tokenizer."""
        causal_lm = self.unwrap_causal_lm()

        if self.model.__class__.__name__ == "FullyShardedDataParallel":
            import torch.distributed as dist
            from torch.distributed.fsdp import (
                FullStateDictConfig,
                FullyShardedDataParallel as FSDP,
                StateDictType,
            )

            config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
            with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT, config):
                state_dict = self.model.state_dict()

            if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
                return
            state_dict = {
                key: value.detach().cpu()
                if isinstance(value, torch.Tensor) and value.device.type != "cpu"
                else value
                for key, value in state_dict.items()
            }
            causal_lm.save_pretrained(save_path, state_dict=state_dict)
        else:
            causal_lm.save_pretrained(save_path)

        self.tokenizer.save_pretrained(save_path)
        meta_path = Path(save_path) / "musiclayout_meta.json"
        with open(meta_path, "w") as f:
            json.dump({"old_vocab_size": self.old_vocab_size}, f, indent=2)
        logger.info(f"Saved model + tokenizer to {save_path}")

    @classmethod
    def from_pretrained(cls, path: str, **kwargs) -> "MusicLayoutLM":
        """Load a previously saved MusicLayoutLM.

        The saved model already has extended embeddings, so we skip
        re-adding tokens.
        """
        instance = cls.__new__(cls)
        nn.Module.__init__(instance)

        instance.tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        instance.model = AutoModelForCausalLM.from_pretrained(
            path, trust_remote_code=True, **kwargs
        )
        num_added = instance.tokenizer.add_special_tokens(
            {"additional_special_tokens": PLAN_SPECIAL_TOKENS}
        )
        if num_added > 0:
            instance.model.resize_token_embeddings(len(instance.tokenizer))
            logger.info(
                "Added %d missing plan tokens while loading %s",
                num_added,
                path,
            )
        meta_path = Path(path) / "musiclayout_meta.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            instance.old_vocab_size = int(
                meta.get("old_vocab_size", len(instance.tokenizer))
            )
        else:
            instance.old_vocab_size = len(instance.tokenizer) - len(PLAN_SPECIAL_TOKENS)
        instance._grad_hooks_registered = False
        instance._grad_hook_handles = []
        instance._stage1_row_masked_parameters = []
        instance._fsdp_replicated_parameters = []
        instance.fsdp_enabled = False

        if instance.tokenizer.pad_token is None:
            instance.tokenizer.pad_token = instance.tokenizer.eos_token

        return instance
