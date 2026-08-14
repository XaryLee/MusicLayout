"""
Multi-stage trainer for MusicLayoutLM.

Drives stage1 -> stage2 -> stage3 training progression:
  - Each stage: prepare_trainable() -> build dataloaders -> reset optimizer -> train
  - Stage 1: plan task only (new token warm-up)
  - Stage 2: plan + layout2audio multi-task (interleaved batches)
  - Stage 3: unified task (end-to-end)

Paper correspondence — ``Training Strategy`` (§Methodology): Stage 1 learns
c -> l; Stage 2 alternates that task with c,l -> a. Checkpoints are selected
by development layout-to-audio loss, as specified in §Experiments.
"""

from __future__ import annotations

import gc
import json
import logging
import difflib
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from musiclayout.layout_lm import MusicLayoutLM
from musiclayout.dataset import (
    ACEStepPlannerDataset,
    InterleavedMultiTaskSampler,
    make_collate_fn,
)
from musiclayout.run_inference import (
    generate_codes,
    generate_plan,
    _has_explicit_layout_plan,
    _has_musiclayout_plan,
)

logger = logging.getLogger(__name__)


def _schema_valid(plan_text: str) -> bool:
    return _has_musiclayout_plan(plan_text)


def _resolve_eval_every_n_epochs(*configs: Optional[dict]) -> int:
    for config in configs:
        if config and "eval_every_n_epochs" in config:
            interval = int(config["eval_every_n_epochs"])
            if interval < 1:
                raise ValueError("eval_every_n_epochs must be >= 1")
            return interval
    return 1


def _resolve_checkpoint_example_tasks(config: dict) -> List[str]:
    tasks = config.get("checkpoint_example_tasks")
    if tasks is None:
        tasks = config.get("checkpoint_example_task", "plan")
    if isinstance(tasks, str):
        tasks = [tasks]
    out = [str(task) for task in tasks]
    if not out:
        return ["plan"]
    return out


def _resolve_eval_tasks(stage_config: dict, global_config: dict, stage_tasks: List[str]) -> tuple[List[str], str]:
    """Resolve eval tasks with stage overrides before global defaults."""
    if "eval_tasks" in stage_config:
        raw_eval_tasks = stage_config["eval_tasks"]
    elif "eval_task" in stage_config:
        raw_eval_tasks = stage_config["eval_task"]
    elif "eval_tasks" in global_config:
        raw_eval_tasks = global_config["eval_tasks"]
    elif "eval_task" in global_config:
        raw_eval_tasks = global_config["eval_task"]
    else:
        raw_eval_tasks = stage_tasks[-1] if stage_tasks else "uni"

    if isinstance(raw_eval_tasks, str):
        eval_tasks = [raw_eval_tasks]
    else:
        eval_tasks = [str(task) for task in raw_eval_tasks]
    if not eval_tasks:
        raise ValueError("eval_tasks must not be empty")

    eval_monitor_task = stage_config.get(
        "eval_monitor_task",
        global_config.get("eval_monitor_task", eval_tasks[-1]),
    )
    eval_monitor_task = str(eval_monitor_task)
    if eval_monitor_task not in eval_tasks:
        eval_tasks.append(eval_monitor_task)
    return eval_tasks, eval_monitor_task


def _resolve_restore_best_after_stage(
    stage_config: dict,
    global_config: dict,
    early_stopping_patience: Optional[int],
) -> bool:
    if "restore_best_after_stage" in stage_config:
        return bool(stage_config["restore_best_after_stage"])
    if "restore_best_after_stage" in global_config:
        return bool(global_config["restore_best_after_stage"])
    return early_stopping_patience is not None


def _resolve_stage_fsdp_config(stage_config: dict, global_config: dict) -> dict:
    """Resolve FSDP settings for one stage."""

    fsdp_config = dict(global_config.get("fsdp", {}))
    stage_fsdp = stage_config.get("fsdp")
    if stage_fsdp:
        fsdp_config.update(stage_fsdp)
    tuning_mode = str(stage_config.get("tuning_mode", ""))
    if (
        tuning_mode in {"stage2", "stage3"}
        and "replicate_vocab_parameters" not in (stage_fsdp or {})
    ):
        fsdp_config["replicate_vocab_parameters"] = False
    return fsdp_config


class MultiStageTrainer:
    """Multi-stage trainer for MusicLayoutLM."""

    def __init__(
        self,
        model: MusicLayoutLM,
        config: dict,
        device: str = "cpu",
        distributed: bool = False,
        rank: int = 0,
        world_size: int = 1,
        is_main_process: bool = True,
        fsdp_enabled: bool = False,
    ):
        self.model = model
        self.config = config
        self.device = torch.device(device)
        self.distributed = distributed
        self.rank = rank
        self.world_size = world_size
        self.is_main_process = is_main_process
        self.fsdp_enabled = fsdp_enabled
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self._optimizer_base_lrs: List[float] = []

        self.checkpoint_dir = Path(
            config.get("checkpoint_dir", "checkpoints/musiclayout")
        )
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.log_every = config.get("log_every_n_steps", 10)
        self._global_step = 0
        self._history: List[dict] = []
        self._last_eval: Dict[str, float] = {}
        self._last_logits_for_metrics: Optional[torch.Tensor] = None
        self._capture_logits_for_metrics = True
        self._active_fsdp_config = dict(config.get("fsdp", {}))

    def _barrier(self) -> None:
        if self.distributed and dist.is_available() and dist.is_initialized():
            dist.barrier()

    def _set_loader_epoch(self, loader_or_loaders, epoch: int) -> None:
        loaders = loader_or_loaders.values() if isinstance(loader_or_loaders, dict) else [loader_or_loaders]
        for loader in loaders:
            sampler = getattr(loader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

    def _reduce_eval_totals(self, total_loss: float, total_steps: int) -> tuple[float, int]:
        if not (self.distributed and dist.is_available() and dist.is_initialized()):
            return total_loss, total_steps
        values = torch.tensor(
            [float(total_loss), float(total_steps)],
            device=self.device,
            dtype=torch.float64,
        )
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
        return float(values[0].item()), int(values[1].item())

    def _reduce_metric_totals(
        self,
        total_loss: float,
        total_steps: int,
        top1_correct: int,
        top10_correct: int,
        topk_total: int,
    ) -> tuple[float, int, int, int, int]:
        if not (self.distributed and dist.is_available() and dist.is_initialized()):
            return total_loss, total_steps, top1_correct, top10_correct, topk_total
        values = torch.tensor(
            [
                float(total_loss),
                float(total_steps),
                float(top1_correct),
                float(top10_correct),
                float(topk_total),
            ],
            device=self.device,
            dtype=torch.float64,
        )
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
        return (
            float(values[0].item()),
            int(values[1].item()),
            int(values[2].item()),
            int(values[3].item()),
            int(values[4].item()),
        )

    def _reset_optimizer(self, stage_config: dict):
        """Create AdamW optimizer for current stage's trainable parameters."""
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError("No trainable parameters for this stage.")

        weight_decay = float(stage_config.get("weight_decay", 0.01))
        decay_exempt = self.model.stage1_weight_decay_exempt_parameters()
        decay_exempt_ids = {id(parameter) for parameter in decay_exempt}
        decay_params = [
            parameter
            for parameter in trainable_params
            if id(parameter) not in decay_exempt_ids
        ]
        optimizer_groups = []
        if decay_params:
            optimizer_groups.append(
                {"params": decay_params, "weight_decay": weight_decay}
            )
        if decay_exempt:
            optimizer_groups.append(
                {"params": decay_exempt, "weight_decay": 0.0}
            )

        self.optimizer = torch.optim.AdamW(
            optimizer_groups,
            lr=stage_config.get("learning_rate", 1e-4),
        )
        self._optimizer_base_lrs = [
            float(group["lr"]) for group in self.optimizer.param_groups
        ]

        trainable_count = sum(p.numel() for p in trainable_params)
        total_count = sum(p.numel() for p in self.model.parameters())
        logger.info(
            "Optimizer reset: %s / %s trainable params; "
            "weight_decay=%s, row-masked no-decay params=%s",
            f"{trainable_count:,}",
            f"{total_count:,}",
            weight_decay,
            f"{sum(parameter.numel() for parameter in decay_exempt):,}",
        )

    def _set_optimizer_lr_scale(self, scale: float) -> None:
        if self.optimizer is None or not hasattr(self.optimizer, "param_groups"):
            return
        if not self._optimizer_base_lrs:
            self._optimizer_base_lrs = [
                float(group["lr"]) for group in self.optimizer.param_groups
            ]
        clamped = max(float(scale), 0.0)
        for group, base_lr in zip(self.optimizer.param_groups, self._optimizer_base_lrs):
            group["lr"] = base_lr * clamped

    def _sync_fsdp_replicated_gradients(self) -> None:
        """Average gradients for parameters intentionally excluded from FSDP."""
        if not (
            self.fsdp_enabled
            and self.distributed
            and dist.is_available()
            and dist.is_initialized()
        ):
            return
        for parameter in self.model.fsdp_replicated_parameters():
            if parameter.grad is None:
                continue
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            parameter.grad.div_(self.world_size)

    def _resolve_stage_warmup_steps(
        self,
        stage_config: dict,
        batches_per_epoch: int,
        grad_accum: int,
        epochs: int,
    ) -> int:
        warmup_steps = stage_config.get("warmup_steps", self.config.get("warmup_steps"))
        if warmup_steps is not None:
            resolved = int(warmup_steps)
            if resolved < 0:
                raise ValueError("warmup_steps must be >= 0")
            return resolved

        warmup_ratio = float(
            stage_config.get("warmup_ratio", self.config.get("warmup_ratio", 0.05))
        )
        if warmup_ratio <= 0:
            return 0
        if warmup_ratio > 1:
            raise ValueError("warmup_ratio must be <= 1")

        optimizer_steps_per_epoch = max(
            1,
            (int(batches_per_epoch) + int(grad_accum) - 1) // int(grad_accum),
        )
        optimizer_steps_per_stage = optimizer_steps_per_epoch * max(1, int(epochs))
        return max(1, round(optimizer_steps_per_stage * warmup_ratio))

    def _optimizer_step_with_stage_warmup(
        self,
        warmup_steps: int,
        optimizer_step_in_stage: int,
    ) -> int:
        if warmup_steps > 0:
            lr_scale = min(1.0, (optimizer_step_in_stage + 1) / warmup_steps)
            self._set_optimizer_lr_scale(lr_scale)
        self.optimizer.step()
        return optimizer_step_in_stage + 1

    def _build_dataloader(
        self,
        task_type: str,
        split: str = "train",
        stage_config: Optional[dict] = None,
        data_path: Optional[str] = None,
    ) -> DataLoader:
        """Build a DataLoader for one task type."""
        stage_config = stage_config or {}
        data_path = data_path or self.config.get(
            "training_jsonl", "data/acestep_training_9_1_stage1safe.jsonl"
        )
        max_seq_len = self.config.get("max_seq_len", 4096)
        batch_size = stage_config.get("batch_size", self.config.get("batch_size", 4))

        dataset = ACEStepPlannerDataset(
            data_path=data_path,
            tokenizer=self.model.tokenizer,
            task_type=task_type,
            split=split,
            max_seq_len=max_seq_len,
            semantic_plan_source=stage_config.get("semantic_plan_source", "mixed"),
            semantic_generated_plan_prob=stage_config.get(
                "semantic_generated_plan_prob", 0.5
            ),
            train_think_loss=bool(
                stage_config.get(
                    "train_think_loss",
                    self.config.get("train_think_loss", False),
                )
            ),
            uni_train_think_loss=stage_config.get(
                "uni_train_think_loss",
                self.config.get("uni_train_think_loss"),
            ),
            seed=stage_config.get("seed", self.config.get("seed", 42)),
        )

        pad_token_id = self.model.tokenizer.pad_token_id or 0
        sampler = None
        if self.distributed:
            sampler = DistributedSampler(
                dataset,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=(split == "train"),
                drop_last=False,
                seed=int(stage_config.get("seed", self.config.get("seed", 42))),
            )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train" and sampler is None),
            sampler=sampler,
            collate_fn=make_collate_fn(pad_token_id),
            drop_last=False,
        )

    def _prepare_stage_data_path(self, stage_config: dict) -> str:
        """Return the JSONL path to use for the current stage.

        For stage-2 semantic training, optionally materialize generated plans into a
        stage-local JSONL so semantic batches can consume model-produced plans.
        """
        data_path = self.config.get(
            "training_jsonl", "data/acestep_training_9_1_stage1safe.jsonl"
        )
        tasks = stage_config.get("tasks", [])
        plan_source = stage_config.get("semantic_plan_source", "mixed")

        if "semantic" not in tasks or plan_source not in {"generated", "mixed"}:
            return data_path

        output_path = stage_config.get(
            "generated_plan_cache_path",
            str(
                self.checkpoint_dir
                / f"{stage_config['tuning_mode']}_generated_plans.jsonl"
            ),
        )
        refresh = stage_config.get("refresh_generated_plans", True)
        if not refresh and Path(output_path).exists():
            logger.info(f"Reusing generated-plan cache: {output_path}")
            return output_path

        self._materialize_generated_plans(
            input_path=data_path,
            output_path=output_path,
            stage_config=stage_config,
        )
        self._barrier()
        return output_path

    def _materialize_generated_plans(
        self,
        input_path: str,
        output_path: str,
        stage_config: dict,
    ):
        """Generate stage-local plan predictions and write an augmented JSONL.

        This gives stage-2 semantic training access to model-produced plans while
        preserving the original gold plan in `plan_text`.
        """
        logger.info(f"Materializing generated plans into {output_path}")

        with open(input_path) as f:
            records = [json.loads(line) for line in f if line.strip()]

        max_new_tokens = int(stage_config.get("generated_plan_max_new_tokens", 800))
        temperature = float(stage_config.get("generated_plan_temperature", 0.0))
        top_p = float(stage_config.get("generated_plan_top_p", 0.95))

        os_training = self.model.training
        self.model.eval()

        generated = 0
        fallback = 0

        try:
            for record in records:
                try:
                    cot_text, plan_text = generate_plan(
                        model=self.model,
                        caption=record["caption"],
                        lyrics=record.get("lyrics", ""),
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        enforce_schema_layout=bool(
                            stage_config.get("generated_plan_enforce_schema_layout", True)
                        ),
                    )
                    if not _has_explicit_layout_plan(plan_text):
                        raise ValueError("generated plan text was empty or malformed")
                    record["generated_cot_text"] = cot_text
                    record["generated_plan_text"] = plan_text
                    generated += 1
                except Exception as exc:
                    logger.warning(
                        "Generated-plan fallback for %s: %s",
                        record.get("song_id", "unknown"),
                        exc,
                    )
                    record["generated_cot_text"] = None
                    record["generated_plan_text"] = record.get("plan_text", "")
                    fallback += 1
        finally:
            self.model.train(os_training)

        if self.is_main_process:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                for record in records:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

            logger.info(
                "Generated-plan cache written: %s (%d generated, %d fallback)",
                output_path,
                generated,
                fallback,
            )

    def train_stage(self, stage_config: dict) -> Dict[str, float]:
        """Run one training stage.

        Args:
            stage_config: Dict with keys:
                - tuning_mode: "stage1", "stage2", "stage3"
                - epochs: int
                - learning_rate: float
                - tasks: list of task type strings
                - batch_size: int (optional)
                - gradient_accumulation: int (optional)
                - warmup_ratio: float (optional; default 0.05, per stage)
                - warmup_steps: int (optional; overrides warmup_ratio, per stage)
        """
        tuning_mode = stage_config["tuning_mode"]
        epochs = stage_config.get("epochs", 50)
        tasks = stage_config.get("tasks", ["plan"])
        grad_accum = stage_config.get(
            "gradient_accumulation",
            self.config.get("gradient_accumulation", 1),
        )
        eval_each_epoch = bool(stage_config.get("eval_each_epoch", self.config.get("eval_each_epoch", False)))
        eval_every_n_epochs = _resolve_eval_every_n_epochs(
            stage_config,
            self.config,
        )
        eval_split = stage_config.get("eval_split", self.config.get("eval_split", "dev"))
        eval_tasks, eval_monitor_task = _resolve_eval_tasks(
            stage_config,
            self.config,
            tasks,
        )
        early_stopping_patience = stage_config.get(
            "early_stopping_patience", self.config.get("early_stopping_patience")
        )
        min_delta = float(stage_config.get("early_stopping_min_delta", self.config.get("early_stopping_min_delta", 0.0)))
        train_accuracy = bool(
            stage_config.get("train_accuracy", self.config.get("train_accuracy", True))
        )
        self._capture_logits_for_metrics = train_accuracy
        best_eval = float("inf")
        best_epoch = 0
        epochs_without_improvement = 0
        checkpoint_epochs = stage_config.get(
            "checkpoint_epochs",
            self.config.get("checkpoint_epochs"),
        )
        if checkpoint_epochs is not None:
            checkpoint_epochs = {int(epoch) for epoch in checkpoint_epochs}

        logger.info(f"\n{'=' * 60}")
        logger.info(f"Starting {tuning_mode}: {epochs} epochs, tasks={tasks}")
        logger.info(f"{'=' * 60}")
        if "semantic" in tasks:
            logger.warning(
                "Task 'semantic' omits explicit layout supervision. Use 'layout2audio' for "
                "gold-layout-conditioned audio experiments."
            )

        # 1. Configure parameter freezing
        self.model.prepare_trainable(tuning_mode, stage_config=stage_config)
        if not self.fsdp_enabled:
            self.model.to(self.device)

        # 2. Reset optimizer
        self._reset_optimizer(stage_config)

        # 3. Prepare stage-local data if needed, then build dataloaders
        data_path = self._prepare_stage_data_path(stage_config)

        if len(tasks) == 1:
            loader = self._build_dataloader(
                tasks[0], "train", stage_config, data_path=data_path
            )
            batches_per_epoch = len(loader)
        else:
            # Multi-task: interleaved sampling
            loaders = {
                task: self._build_dataloader(
                    task, "train", stage_config, data_path=data_path
                )
                for task in tasks
            }
            batches_per_epoch = len(InterleavedMultiTaskSampler(loaders))
        warmup_steps = self._resolve_stage_warmup_steps(
            stage_config=stage_config,
            batches_per_epoch=batches_per_epoch,
            grad_accum=grad_accum,
            epochs=epochs,
        )
        if warmup_steps > 0:
            logger.info(
                "Using per-stage LR warmup: %d optimizer steps (%d batches/epoch, grad_accum=%d, epochs=%d)",
                warmup_steps,
                batches_per_epoch,
                grad_accum,
                epochs,
            )

        # 4. Training loop
        stage_losses = []
        optimizer_step_in_stage = 0
        for epoch in range(epochs):
            self.model.train()
            self._set_loader_epoch(loaders if len(tasks) > 1 else loader, epoch)
            epoch_loss = 0.0
            epoch_steps = 0
            epoch_top1_correct = 0
            epoch_top10_correct = 0
            epoch_topk_total = 0
            epoch_task_topk: Dict[str, dict] = {}
            epoch_task_losses: Dict[str, dict] = {}
            skipped_zero_label_batches = 0
            t0 = time.time()

            if len(tasks) == 1:
                batch_iter = ((tasks[0], batch) for batch in loader)
            else:
                batch_iter = InterleavedMultiTaskSampler(loaders)

            self.optimizer.zero_grad()

            for step_in_epoch, (task_name, batch) in enumerate(batch_iter):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                if not torch.any(labels != -100):
                    skipped_zero_label_batches += 1
                    if self.is_main_process:
                        logger.warning(
                            "  [%s] epoch=%d task=%s skipped batch with no supervised labels",
                            tuning_mode,
                            epoch + 1,
                            task_name,
                        )
                    continue
                uni_plan_mask = batch.get("uni_plan_mask")
                if uni_plan_mask is not None:
                    uni_plan_mask = uni_plan_mask.to(self.device)
                think_mask = batch.get("think_mask")
                if think_mask is not None:
                    think_mask = think_mask.to(self.device)
                layout_start_mask = batch.get("layout_start_mask")
                if layout_start_mask is not None:
                    layout_start_mask = layout_start_mask.to(self.device)

                self._last_logits_for_metrics = None
                if tuning_mode == "stage3" and task_name == "uni":
                    loss_uni_plan_weight = stage_config.get(
                        "loss_uni_plan_weight",
                        self.config.get("loss_uni_plan_weight", 1.0),
                    )
                    loss_uni_think_weight = stage_config.get(
                        "loss_uni_think_weight",
                        self.config.get("loss_uni_think_weight", 1.0),
                    )
                    loss = (
                        self._compute_weighted_uni_loss(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels,
                            uni_plan_mask=uni_plan_mask,
                            think_mask=think_mask,
                            loss_uni_plan_weight=loss_uni_plan_weight,
                            loss_uni_think_weight=loss_uni_think_weight,
                        )
                        / grad_accum
                    )
                elif task_name == "plan":
                    loss_plan_layout_weight = stage_config.get(
                        "loss_plan_layout_weight",
                        self.config.get("loss_plan_layout_weight", 1.0),
                    )
                    loss_plan_boundary_weight = stage_config.get(
                        "loss_plan_boundary_weight",
                        self.config.get("loss_plan_boundary_weight", 1.0),
                    )
                    loss_plan_boundary_tokens = int(
                        stage_config.get(
                            "loss_plan_boundary_tokens",
                            self.config.get("loss_plan_boundary_tokens", 1),
                        )
                    )
                    loss = (
                        self._compute_weighted_plan_loss(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            labels=labels,
                            layout_mask=uni_plan_mask,
                            layout_start_mask=layout_start_mask,
                            loss_plan_layout_weight=loss_plan_layout_weight,
                            loss_plan_boundary_weight=loss_plan_boundary_weight,
                            loss_plan_boundary_tokens=loss_plan_boundary_tokens,
                        )
                        / grad_accum
                    )
                else:
                    outputs = self.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    if train_accuracy:
                        self._last_logits_for_metrics = outputs.logits.detach()
                    loss = outputs.loss / grad_accum
                loss.backward()

                if train_accuracy:
                    batch_top1, batch_top10, batch_topk_total = self._compute_topk_counts(
                        self._last_logits_for_metrics,
                        labels,
                    )
                else:
                    batch_top1, batch_top10, batch_topk_total = 0, 0, 0

                if (epoch_steps + 1) % grad_accum == 0:
                    self._sync_fsdp_replicated_gradients()
                    if self.fsdp_enabled and hasattr(self.model.model, "clip_grad_norm_"):
                        self.model.model.clip_grad_norm_(max_norm=1.0)
                    else:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), max_norm=1.0
                        )
                    optimizer_step_in_stage = self._optimizer_step_with_stage_warmup(
                        warmup_steps,
                        optimizer_step_in_stage,
                    )
                    self.optimizer.zero_grad()
                    self._global_step += 1

                epoch_loss += loss.item() * grad_accum
                epoch_steps += 1
                epoch_top1_correct += batch_top1
                epoch_top10_correct += batch_top10
                epoch_topk_total += batch_topk_total
                task_loss = epoch_task_losses.setdefault(
                    task_name,
                    {"loss": 0.0, "steps": 0},
                )
                task_loss["loss"] += loss.item() * grad_accum
                task_loss["steps"] += 1
                if train_accuracy and batch_topk_total > 0:
                    task_topk = epoch_task_topk.setdefault(
                        task_name,
                        {"top1": 0, "top10": 0, "total": 0},
                    )
                    task_topk["top1"] += batch_top1
                    task_topk["top10"] += batch_top10
                    task_topk["total"] += batch_topk_total

                if self._global_step % self.log_every == 0 and epoch_steps > 0:
                    avg = epoch_loss / epoch_steps
                    message = (
                        f"  [{tuning_mode}] epoch={epoch + 1}/{epochs} "
                        f"step={self._global_step} task={task_name} "
                        f"loss={loss.item() * grad_accum:.4f} avg={avg:.4f}"
                    )
                    if train_accuracy:
                        top1_acc = batch_top1 / max(batch_topk_total, 1)
                        top10_acc = batch_top10 / max(batch_topk_total, 1)
                        avg_top1_acc = epoch_top1_correct / max(epoch_topk_total, 1)
                        avg_top10_acc = epoch_top10_correct / max(epoch_topk_total, 1)
                        message += (
                            f" top1_acc={top1_acc:.4f} top10_acc={top10_acc:.4f} "
                            f"avg_top1_acc={avg_top1_acc:.4f} "
                            f"avg_top10_acc={avg_top10_acc:.4f}"
                        )
                    logger.info(message)

            # Flush remaining gradients
            if epoch_steps % grad_accum != 0:
                self._sync_fsdp_replicated_gradients()
                if self.fsdp_enabled and hasattr(self.model.model, "clip_grad_norm_"):
                    self.model.model.clip_grad_norm_(max_norm=1.0)
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer_step_in_stage = self._optimizer_step_with_stage_warmup(
                    warmup_steps,
                    optimizer_step_in_stage,
                )
                self.optimizer.zero_grad()
                self._global_step += 1

            dt = time.time() - t0
            (
                reduced_loss,
                reduced_steps,
                reduced_top1_correct,
                reduced_top10_correct,
                reduced_topk_total,
            ) = self._reduce_metric_totals(
                epoch_loss,
                epoch_steps,
                epoch_top1_correct,
                epoch_top10_correct,
                epoch_topk_total,
            )
            avg_loss = reduced_loss / max(reduced_steps, 1)
            stage_losses.append(avg_loss)
            epoch_message = (
                f"  [{tuning_mode}] Epoch {epoch + 1}/{epochs} done: "
                f"avg_loss={avg_loss:.4f}"
            )
            if train_accuracy:
                top1_acc = reduced_top1_correct / max(reduced_topk_total, 1)
                top10_acc = reduced_top10_correct / max(reduced_topk_total, 1)
                epoch_message += (
                    f" top1_acc={top1_acc:.4f} top10_acc={top10_acc:.4f}"
                )
            if skipped_zero_label_batches:
                epoch_message += f" skipped_zero_label_batches={skipped_zero_label_batches}"
            epoch_message += f" ({dt:.1f}s, {epoch_steps} steps)"
            logger.info(epoch_message)
            if train_accuracy and tuning_mode in {"stage2", "stage3"}:
                layout2audio_loss = epoch_task_losses.get("layout2audio")
                layout2audio_topk = epoch_task_topk.get("layout2audio")
                if layout2audio_loss:
                    (
                        task_loss_total,
                        task_steps_total,
                        _task_top1_for_loss,
                        _task_top10_for_loss,
                        _task_topk_for_loss,
                    ) = self._reduce_metric_totals(
                        layout2audio_loss["loss"],
                        layout2audio_loss["steps"],
                        0,
                        0,
                        0,
                    )
                    train_layout2audio_loss = task_loss_total / max(
                        task_steps_total, 1
                    )
                else:
                    train_layout2audio_loss = float("nan")
                if layout2audio_topk:
                    (
                        _task_loss,
                        _task_steps,
                        task_top1_correct,
                        task_top10_correct,
                        task_topk_total,
                    ) = self._reduce_metric_totals(
                        0.0,
                        0,
                        layout2audio_topk["top1"],
                        layout2audio_topk["top10"],
                        layout2audio_topk["total"],
                    )
                    if self.is_main_process:
                        logger.info(
                            "  [%s] Train layout2audio top-k after epoch %d: "
                            "avg_loss=%.4f top1_acc=%.4f top10_acc=%.4f tokens=%d",
                            tuning_mode,
                            epoch + 1,
                            train_layout2audio_loss,
                            task_top1_correct / max(task_topk_total, 1),
                            task_top10_correct / max(task_topk_total, 1),
                            task_topk_total,
                        )
                elif layout2audio_loss and self.is_main_process:
                    logger.info(
                        "  [%s] Train layout2audio after epoch %d: avg_loss=%.4f",
                        tuning_mode,
                        epoch + 1,
                        train_layout2audio_loss,
                    )

            # Save checkpoint periodically
            if checkpoint_epochs is not None:
                should_save_checkpoint = (epoch + 1) in checkpoint_epochs
            else:
                save_every = stage_config.get("save_every", max(epochs // 5, 1))
                should_save_checkpoint = (
                    (epoch + 1) % save_every == 0 or (epoch + 1) == epochs
                )
            if should_save_checkpoint:
                self._save_checkpoint(tuning_mode, epoch + 1, avg_loss)

            if eval_each_epoch and (epoch + 1) % eval_every_n_epochs == 0:
                try:
                    eval_zero_gen = bool(
                        stage_config.get(
                            "eval_zero_gen",
                            self.config.get("eval_zero_gen", False),
                        )
                    )
                    eval_results = {}
                    for eval_task in eval_tasks:
                        if eval_zero_gen and eval_task in {"plan", "semantic"}:
                            eval_result = self.evaluate_zero_generation(
                                split=eval_split,
                                task_type=eval_task,
                                stage_config=stage_config,
                            )
                            eval_mode = "zero_gen"
                        else:
                            if eval_zero_gen:
                                logger.info(
                                    "eval_zero_gen skipped for %s (falls back to teacher forced)",
                                    eval_task,
                                )
                            eval_result = self.evaluate(
                                split=eval_split,
                                task_type=eval_task,
                                stage_config=stage_config,
                            )
                            eval_mode = "teacher_forced"
                        eval_results[eval_task] = {
                            "mode": eval_mode,
                            "metrics": eval_result,
                        }
                        logger.info(
                            "  [%s] Eval after epoch %d: %s/%s mode=%s metrics=%s",
                            tuning_mode,
                            epoch + 1,
                            eval_split,
                            eval_task,
                            eval_mode,
                            json.dumps(eval_result, ensure_ascii=False),
                        )

                    monitor_eval = eval_results[eval_monitor_task]
                    eval_loss = float(monitor_eval["metrics"]["avg_loss"])
                    self._last_eval = {
                        "stage": tuning_mode,
                        "epoch": epoch + 1,
                        "split": eval_split,
                        "task": eval_monitor_task,
                        "mode": monitor_eval["mode"],
                        "avg_loss": eval_loss,
                        "all_eval_results": {
                            task: result["metrics"] for task, result in eval_results.items()
                        },
                        **{
                            k: v
                            for k, v in monitor_eval["metrics"].items()
                            if k != "avg_loss"
                        },
                    }
                    logger.info(
                        "  [%s] Early-stop monitor after epoch %d: %s/%s loss=%.4f",
                        tuning_mode,
                        epoch + 1,
                        eval_split,
                        eval_monitor_task,
                        eval_loss,
                    )
                    if eval_loss < best_eval - min_delta:
                        best_eval = eval_loss
                        best_epoch = epoch + 1
                        epochs_without_improvement = 0
                        self._save_checkpoint(
                            f"{tuning_mode}_best_{eval_split}_{eval_monitor_task}",
                            epoch + 1,
                            eval_loss,
                        )
                    else:
                        epochs_without_improvement += 1
                    if (
                        early_stopping_patience is not None
                        and epochs_without_improvement >= int(early_stopping_patience)
                    ):
                        logger.info(
                            "Early stopping %s at epoch %d: best %s/%s loss %.4f at epoch %d",
                            tuning_mode,
                            epoch + 1,
                            eval_split,
                            eval_monitor_task,
                            best_eval,
                            best_epoch,
                        )
                        break
                except Exception as exc:
                    if early_stopping_patience is not None or bool(
                        stage_config.get("eval_fail_fast", self.config.get("eval_fail_fast", True))
                    ):
                        raise
                    logger.warning(
                        "  [%s] epoch eval failed for %s/%s: %s",
                        tuning_mode,
                        eval_split,
                        ",".join(eval_tasks),
                        exc,
                    )

            for monitor_config in stage_config.get("monitor_evals", []):
                monitor_every_n_epochs = _resolve_eval_every_n_epochs(
                    monitor_config,
                    stage_config,
                    self.config,
                )
                if (epoch + 1) % monitor_every_n_epochs != 0:
                    continue
                monitor_result = self._run_monitor_eval(
                    monitor_config=monitor_config,
                    default_split=eval_split,
                    epoch=epoch + 1,
                    tuning_mode=tuning_mode,
                )
                logger.info(
                    "  [%s] Monitor eval after epoch %d: %s",
                    tuning_mode,
                    epoch + 1,
                    json.dumps(monitor_result, ensure_ascii=False),
                )

        self._set_optimizer_lr_scale(1.0)

        restore_best = _resolve_restore_best_after_stage(
            stage_config,
            self.config,
            early_stopping_patience,
        )
        if restore_best and best_epoch:
            best_checkpoint = (
                self.checkpoint_dir
                / f"{tuning_mode}_best_{eval_split}_{eval_monitor_task}_epoch{best_epoch}"
            )
            self._restore_model_checkpoint(best_checkpoint)

        summary = {
            "stage": tuning_mode,
            "final_loss": stage_losses[-1] if stage_losses else float("nan"),
            "min_loss": min(stage_losses) if stage_losses else float("nan"),
            "total_steps": self._global_step,
        }
        if best_epoch:
            summary.update(
                {
                    "best_eval_split": eval_split,
                    "best_eval_task": eval_monitor_task,
                    "best_eval_loss": best_eval,
                    "best_eval_epoch": best_epoch,
                }
            )
        self._history.append(summary)
        return summary

    def _restore_model_checkpoint(
        self,
        checkpoint_path: Path,
        *,
        parameter_dtype: Optional[torch.dtype] = None,
        compute_dtype: Optional[torch.dtype] = None,
        fsdp_config: Optional[dict] = None,
    ) -> None:
        """Reload a stage-best checkpoint before advancing to the next stage."""
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Best checkpoint does not exist: {checkpoint_path}"
            )
        self._barrier()

        causal_lm = self.model.unwrap_causal_lm()
        try:
            current_dtype = next(causal_lm.parameters()).dtype
        except StopIteration:
            current_dtype = torch.float32
        load_dtype = parameter_dtype or current_dtype
        forward_dtype = compute_dtype or current_dtype
        del causal_lm

        self.optimizer = None
        self._optimizer_base_lrs = []
        self._last_logits_for_metrics = None
        old_model = self.model
        del self.model
        del old_model
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        restored = MusicLayoutLM.from_pretrained(
            str(checkpoint_path),
            torch_dtype=load_dtype,
            device_map=None,
        )
        if self.fsdp_enabled:
            from musiclayout.fsdp_utils import wrap_model_for_fsdp

            restored = wrap_model_for_fsdp(
                restored,
                device=self.device,
                dtype=forward_dtype,
                fsdp_config=fsdp_config or self._active_fsdp_config,
            )
            self._active_fsdp_config = dict(fsdp_config or self._active_fsdp_config)
        else:
            restored.to(self.device)
        self.model = restored
        self._barrier()
        if self.is_main_process:
            logger.info(
                "Restored best checkpoint before next stage: %s",
                checkpoint_path,
            )

    def _checkpoint_for_stage_summary(self, summary: dict) -> Optional[Path]:
        if not summary.get("best_eval_epoch"):
            return None
        return (
            self.checkpoint_dir
            / (
                f"{summary['stage']}_best_{summary['best_eval_split']}_"
                f"{summary['best_eval_task']}_epoch{summary['best_eval_epoch']}"
            )
        )

    def _prepare_for_next_stage(self, current_summary: dict, next_stage: dict) -> None:
        if not self.fsdp_enabled:
            return
        checkpoint_path = self._checkpoint_for_stage_summary(current_summary)
        if checkpoint_path is None:
            return
        next_fsdp_config = _resolve_stage_fsdp_config(next_stage, self.config)
        if next_fsdp_config == self._active_fsdp_config:
            return
        parameter_dtype = self.config.get("parameter_dtype")
        compute_dtype = self.config.get("compute_dtype")
        logger.info(
            "Rewrapping FSDP for next stage %s: fsdp=%s parameter_dtype=%s compute_dtype=%s",
            next_stage.get("tuning_mode"),
            next_fsdp_config,
            parameter_dtype,
            compute_dtype,
        )
        self._restore_model_checkpoint(
            checkpoint_path,
            parameter_dtype=parameter_dtype,
            compute_dtype=compute_dtype,
            fsdp_config=next_fsdp_config,
        )

    def train_all_stages(self):
        """Run all configured training stages sequentially."""
        stages = self.config.get("stages", [])
        for i, stage_config in enumerate(stages):
            logger.info(f"\n*** Stage {i + 1}/{len(stages)} ***")
            self._active_fsdp_config = _resolve_stage_fsdp_config(
                stage_config,
                self.config,
            )
            summary = self.train_stage(stage_config)
            logger.info(f"Stage summary: {summary}")
            if i + 1 < len(stages):
                self._prepare_for_next_stage(summary, stages[i + 1])

        logger.info(
            f"\nTraining complete. History: {json.dumps(self._history, indent=2)}"
        )

        # Save final model
        final_path = self.checkpoint_dir / "final"
        if self.fsdp_enabled or self.is_main_process:
            self.model.save_pretrained(str(final_path))
        self._barrier()
        if self.is_main_process:
            logger.info(f"Final model saved to {final_path}")

    def _save_checkpoint(self, stage: str, epoch: int, loss: float):
        """Save a checkpoint."""
        ckpt_path = self.checkpoint_dir / f"{stage}_epoch{epoch}"
        if self.fsdp_enabled or self.is_main_process:
            self.model.save_pretrained(str(ckpt_path))

        self._write_checkpoint_generation_examples(ckpt_path, stage, epoch, loss)

        if self.is_main_process:
            meta = {
                "stage": stage,
                "epoch": epoch,
                "loss": loss,
                "global_step": self._global_step,
            }
            with open(ckpt_path / "training_meta.json", "w") as f:
                json.dump(meta, f, indent=2)

            logger.info(f"Checkpoint saved: {ckpt_path} (loss={loss:.4f})")
        self._barrier()

    def _write_checkpoint_generation_examples(
        self, ckpt_path: Path, stage: str, epoch: int, loss: float
    ) -> None:
        if not bool(self.config.get("checkpoint_generate_examples", False)):
            return

        split = str(self.config.get("checkpoint_example_split", "dev"))
        task_types = _resolve_checkpoint_example_tasks(self.config)
        sample_count = int(self.config.get("checkpoint_example_samples", 3))
        if sample_count <= 0:
            return
        for task_type in task_types:
            if task_type not in {
                "plan",
                "semantic",
                "layout2audio",
                "prompt2audio",
                "uni",
            }:
                raise ValueError(f"Unknown checkpoint_example_task: {task_type!r}")

        example_config = {
            "eval_data_path": self.config.get("training_jsonl"),
            "schema_version": "musiclayout",
            "eval_zero_gen_max_new_tokens": int(
                self.config.get("checkpoint_example_max_new_tokens", 1000)
            ),
            "eval_zero_gen_temperature": float(
                self.config.get("checkpoint_example_temperature", 0.0)
            ),
            "eval_zero_gen_top_p": self.config.get("checkpoint_example_top_p"),
            "eval_zero_gen_codes_temperature": float(
                self.config.get("checkpoint_example_codes_temperature", 0.85)
            ),
            "eval_zero_gen_codes_top_p": self.config.get(
                "checkpoint_example_codes_top_p", 0.95
            ),
            "eval_zero_gen_max_think_tokens": int(
                self.config.get("checkpoint_example_max_think_tokens", 256)
            ),
            "eval_enforce_schema_layout": bool(
                self.config.get("checkpoint_example_enforce_schema_layout", True)
            ),
            "eval_zero_gen_seed": self.config.get("checkpoint_example_seed"),
        }
        records = self._load_eval_records(split=split, stage_config=example_config)
        records = records[:sample_count]
        if not records:
            logger.warning(
                "No checkpoint generation examples available for split=%s", split
            )
            return

        self.model.eval()
        rows = []
        for task_index, task_type in enumerate(task_types):
            for index, record in enumerate(records):
                self._seed_generation_if_requested(
                    example_config.get("eval_zero_gen_seed"),
                    epoch=epoch,
                    sample_index=task_index * sample_count + index,
                )
                row = self._evaluate_zero_generation_record(
                    record, task_type, example_config
                )
                row["task_type"] = task_type
                rows.append(row)

        if self.is_main_process:
            payload = {
                "stage": stage,
                "epoch": epoch,
                "loss": loss,
                "global_step": self._global_step,
                "split": split,
                "task_types": task_types,
                "samples_per_task": sample_count,
                "sample_count": len(rows),
                "rows": rows,
            }
            with open(ckpt_path / "generation_examples.json", "w") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            self._write_checkpoint_generation_examples_md(ckpt_path, payload)
            logger.info(
                "Checkpoint generation examples saved: %s (%d samples)",
                ckpt_path / "generation_examples.json",
                len(rows),
            )

    @staticmethod
    def _seed_generation_if_requested(
        seed: Optional[int], *, epoch: int, sample_index: int
    ) -> None:
        if seed is None:
            return
        sample_seed = int(seed) + int(epoch) * 1000 + int(sample_index)
        torch.manual_seed(sample_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(sample_seed)

    @staticmethod
    def _write_checkpoint_generation_examples_md(ckpt_path: Path, payload: dict) -> None:
        lines = [
            f"# Generation examples: {payload['stage']} epoch {payload['epoch']}",
            "",
            f"- split: `{payload['split']}`",
            f"- tasks: `{', '.join(payload['task_types'])}`",
            f"- global_step: `{payload['global_step']}`",
            "",
        ]
        for index, row in enumerate(payload["rows"], 1):
            lines.extend(
                [
                    f"## Example {index}: `{row.get('task_type', 'unknown')}` / `{row.get('song_id', 'unknown')}`",
                    "",
                    f"- plan_valid: `{row.get('plan_valid')}`",
                    f"- schema_valid: `{row.get('schema_valid')}`",
                    f"- layout_similarity: `{row.get('layout_similarity', 0.0):.4f}`",
                    f"- segment_count_score: `{row.get('segment_count_score', 0.0):.4f}`",
                ]
            )
            if row.get("error"):
                lines.append(f"- error: `{row['error']}`")
            lines.extend(["", ""])
        with open(ckpt_path / "generation_examples.md", "w") as f:
            f.write("\n".join(lines))

    def _run_monitor_eval(
        self,
        monitor_config: dict,
        default_split: str,
        epoch: int,
        tuning_mode: str,
    ) -> Dict[str, float]:
        name = monitor_config.get("name", monitor_config.get("task_type", "monitor"))
        split = monitor_config.get("split", default_split)
        task_type = monitor_config.get("task_type", "plan")
        mode = monitor_config.get("mode", "teacher_forced")
        if mode == "zero_gen":
            result = self.evaluate_zero_generation(
                split=split,
                task_type=task_type,
                stage_config=monitor_config,
            )
        elif mode in {"teacher_forced", "gold_prefix"}:
            result = self.evaluate(
                split=split,
                task_type=task_type,
                stage_config=monitor_config,
            )
        else:
            raise ValueError(f"Unknown monitor eval mode: {mode!r}")
        result = {
            "stage": tuning_mode,
            "epoch": float(epoch),
            "name": name,
            "split": split,
            "task_type": task_type,
            "mode": mode,
            **result,
        }
        self._write_monitor_eval_report(name=name, result=result)
        return result

    def _write_monitor_eval_report(self, name: str, result: Dict[str, float]) -> None:
        if not self.is_main_process:
            return
        report_dir = self.checkpoint_dir / "monitor_evals"
        report_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        out = report_dir / f"{safe_name}_step{self._global_step}.json"
        with open(out, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

    def evaluate(
        self,
        split: str = "dev",
        task_type: str = "uni",
        stage_config: Optional[dict] = None,
    ) -> Dict[str, float]:
        """Run evaluation on dev set.

        Returns dict with avg_loss.
        """
        stage_config = stage_config or {}
        eval_accuracy = bool(
            stage_config.get("eval_accuracy", self.config.get("eval_accuracy", True))
        )
        loader = self._build_dataloader(task_type, split, stage_config=stage_config)

        self.model.eval()
        total_loss = 0.0
        total_steps = 0
        top1_correct = 0
        top10_correct = 0
        topk_total = 0
        skipped_zero_label_batches = 0

        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                if not torch.any(labels != -100):
                    skipped_zero_label_batches += 1
                    continue

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                total_loss += outputs.loss.item()
                total_steps += 1
                if eval_accuracy:
                    batch_top1, batch_top10, batch_topk_total = self._compute_topk_counts(
                        outputs.logits,
                        labels,
                    )
                    top1_correct += batch_top1
                    top10_correct += batch_top10
                    topk_total += batch_topk_total

        if eval_accuracy:
            (
                total_loss,
                total_steps,
                top1_correct,
                top10_correct,
                topk_total,
            ) = self._reduce_metric_totals(
                total_loss,
                total_steps,
                top1_correct,
                top10_correct,
                topk_total,
            )
        else:
            total_loss, total_steps = self._reduce_eval_totals(total_loss, total_steps)
        avg_loss = total_loss / total_steps if total_steps > 0 else float("inf")
        if self.is_main_process:
            message = f"Eval ({split}, {task_type}): avg_loss={avg_loss:.4f}"
            if eval_accuracy:
                top1_acc = top1_correct / max(topk_total, 1)
                top10_acc = top10_correct / max(topk_total, 1)
                message += f" top1_acc={top1_acc:.4f} top10_acc={top10_acc:.4f}"
            if skipped_zero_label_batches:
                message += f" skipped_zero_label_batches={skipped_zero_label_batches}"
            logger.info(message)
        result = {"avg_loss": avg_loss}
        if eval_accuracy:
            result["top1_acc"] = top1_correct / max(topk_total, 1)
            result["top10_acc"] = top10_correct / max(topk_total, 1)
        return result

    def evaluate_zero_generation(
        self,
        split: str = "dev",
        task_type: str = "plan",
        stage_config: Optional[dict] = None,
    ) -> Dict[str, float]:
        """Evaluate by autoregressive generation rather than gold-prefix CE.

        For ``plan`` this measures whether zero-generated ``think+layout`` is
        schema-valid and roughly similar to the ground-truth layout. For
        ``semantic`` it additionally generates audio codes from the generated
        plan and checks target code-count agreement. The returned ``avg_loss``
        is a pseudo-loss ``1 - composite_score`` so existing early-stopping code
        can still minimize it.
        """
        stage_config = stage_config or {}
        records = self._load_eval_records(split=split, stage_config=stage_config)
        max_records = stage_config.get(
            "eval_zero_gen_samples",
            self.config.get("eval_zero_gen_samples"),
        )
        if max_records is not None:
            records = records[: int(max_records)]
        if not records:
            raise ValueError(f"No records available for zero-generation eval split={split!r}")

        self.model.eval()
        rows: List[dict] = []
        for record in records:
            row = self._evaluate_zero_generation_record(record, task_type, stage_config)
            rows.append(row)

        total = len(rows)
        plan_valid_rate = sum(row["plan_valid"] for row in rows) / total
        schema_valid_rate = sum(row["schema_valid"] for row in rows) / total
        avg_layout_similarity = sum(row["layout_similarity"] for row in rows) / total
        avg_seg_score = sum(row["segment_count_score"] for row in rows) / total
        composite = (
            0.35 * schema_valid_rate
            + 0.30 * plan_valid_rate
            + 0.20 * avg_layout_similarity
            + 0.15 * avg_seg_score
        )

        metrics: Dict[str, float] = {
            "avg_loss": 1.0 - composite,
            "composite_score": composite,
            "plan_valid_rate": plan_valid_rate,
            "schema_valid_rate": schema_valid_rate,
            "avg_layout_similarity": avg_layout_similarity,
            "avg_segment_count_score": avg_seg_score,
            "sample_count": float(total),
        }
        if task_type in {"semantic", "layout2audio", "prompt2audio", "uni"}:
            code_label = task_type  # "semantic" or "layout2audio"
            success_rate = sum(row.get(f"{code_label}_success", row.get("semantic_success", False)) for row in rows) / total
            avg_code_count_score = sum(row.get("code_count_score", 0.0) for row in rows) / total
            avg_code_similarity = sum(row.get("code_similarity", 0.0) for row in rows) / total
            code_composite = (
                0.35 * composite
                + 0.45 * avg_code_similarity
                + 0.10 * success_rate
                + 0.10 * avg_code_count_score
            )
            metrics.update(
                {
                    "avg_loss": 1.0 - code_composite,
                    "composite_score": code_composite,
                    f"{code_label}_success_rate": success_rate,
                    "avg_code_similarity": avg_code_similarity,
                    "avg_code_count_score": avg_code_count_score,
                }
            )

        self._write_zero_generation_eval_report(split, task_type, metrics, rows)
        if self.is_main_process:
            logger.info(
                "Zero-gen eval (%s, %s): %s",
                split,
                task_type,
                json.dumps(metrics, ensure_ascii=False),
            )
        return metrics

    def _load_eval_records(self, split: str, stage_config: dict) -> List[dict]:
        data_path = stage_config.get(
            "eval_data_path",
            self.config.get("training_jsonl", "data/acestep_training_9_1_stage1safe.jsonl"),
        )
        with open(data_path) as f:
            return [
                json.loads(line)
                for line in f
                if line.strip() and json.loads(line).get("split", "train") == split
            ]

    def _evaluate_zero_generation_record(
        self, record: dict, task_type: str, stage_config: dict
    ) -> dict:
        song_id = record.get("song_id", "unknown")
        caption = record.get("caption", "")
        lyrics = record.get("lyrics", "")
        duration_sec = float(record.get("duration_sec") or record.get("duration", 60.0))
        gt_plan = self._normalize_layout(record.get("plan_text", ""))
        row = {
            "song_id": song_id,
            "split": record.get("split"),
            "plan_valid": False,
            "schema_valid": False,
            "layout_similarity": 0.0,
            "segment_count_score": 0.0,
            "error": None,
        }
        try:
            cot_text, plan_text = generate_plan(
                self.model,
                caption=caption,
                lyrics=lyrics,
                duration_sec=duration_sec,
                max_new_tokens=int(stage_config.get("eval_zero_gen_max_new_tokens", 1000)),
                temperature=float(stage_config.get("eval_zero_gen_temperature", 0.0)),
                top_p=stage_config.get("eval_zero_gen_top_p"),
                max_think_tokens=int(stage_config.get("eval_zero_gen_max_think_tokens", 256)),
                enforce_schema_layout=bool(stage_config.get("eval_enforce_schema_layout", True)),
            )
            row["plan_valid"] = _has_explicit_layout_plan(plan_text)
            row["schema_valid"] = _schema_valid(plan_text)
            row["layout_similarity"] = self._layout_similarity(plan_text, gt_plan)
            row["generated_segment_count"] = self._segment_count(plan_text)
            row["gt_segment_count"] = self._segment_count(gt_plan)
            row["segment_count_score"] = self._segment_count_score(
                row["generated_segment_count"], row["gt_segment_count"]
            )
            if task_type in {"semantic", "layout2audio", "prompt2audio", "uni"}:
                codes = generate_codes(
                    self.model,
                    caption=caption,
                    lyrics=lyrics,
                    cot_text=cot_text,
                    plan_text=plan_text,
                    duration_sec=duration_sec,
                    temperature=float(stage_config.get("eval_zero_gen_codes_temperature", 0.0)),
                    top_p=stage_config.get("eval_zero_gen_codes_top_p"),
                    task_type=task_type,
                )
                target_codes = max(1, int(round(duration_sec * 5)))
                gold_codes = [int(code) for code in record.get("audio_codes", [])]
                row["generated_codes"] = len(codes)
                row["target_codes"] = target_codes
                row["gold_codes"] = len(gold_codes)
                row["code_count_score"] = self._count_match_score(len(codes), target_codes)
                row["code_similarity"] = self._code_sequence_similarity(codes, gold_codes)
                row["semantic_success"] = (
                    len(codes) > 0
                    and row["code_count_score"] > 0.8
                    and row["code_similarity"] > 0.05
                )
                row[f"{task_type}_success"] = row["semantic_success"]
        except Exception as exc:
            row["error"] = repr(exc)
        return row

    def _write_zero_generation_eval_report(
        self, split: str, task_type: str, metrics: Dict[str, float], rows: List[dict]
    ) -> None:
        if not self.is_main_process:
            return
        report_dir = self.checkpoint_dir / "eval_zero_gen"
        report_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "split": split,
            "task_type": task_type,
            "global_step": self._global_step,
            "metrics": metrics,
            "rows": rows,
        }
        out = report_dir / f"{task_type}_{split}_step{self._global_step}.json"
        with open(out, "w") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    @staticmethod
    def _normalize_layout(plan_text: str) -> str:
        text = str(plan_text or "").strip()
        if text and not text.startswith("<layout>"):
            text = f"<layout>\n{text}\n</layout>"
        return text

    @staticmethod
    def _layout_similarity(left: str, right: str) -> float:
        norm = lambda value: " ".join(str(value).split()).lower()
        return float(difflib.SequenceMatcher(None, norm(left), norm(right)).ratio())

    @staticmethod
    def _segment_count(plan_text: str) -> int:
        return len(re.findall(r"<seg\b", str(plan_text)))

    @staticmethod
    def _segment_count_score(generated: int, expected: int) -> float:
        if expected <= 0:
            return 1.0 if generated == 0 else 0.0
        return max(0.0, 1.0 - abs(generated - expected) / max(expected, 1))

    @staticmethod
    def _count_match_score(generated: int, expected: int) -> float:
        if expected <= 0:
            return 0.0
        return max(0.0, 1.0 - abs(generated - expected) / expected)

    @staticmethod
    def _code_sequence_similarity(generated: List[int], gold: List[int]) -> float:
        """Cheap sequence similarity for generated-vs-gold audio code IDs."""
        if not generated or not gold:
            return 0.0
        max_len = max(len(generated), len(gold))
        prefix_len = min(len(generated), len(gold))
        prefix_matches = sum(
            1 for left, right in zip(generated[:prefix_len], gold[:prefix_len]) if left == right
        )
        prefix_score = prefix_matches / max_len
        # difflib gives a broader order-aware similarity without O(n*m) memory.
        ratio = difflib.SequenceMatcher(None, generated, gold, autojunk=False).ratio()
        return float(0.5 * prefix_score + 0.5 * ratio)

    @staticmethod
    def _compute_topk_counts(
        logits: Optional[torch.Tensor],
        labels: torch.Tensor,
        top_k: int = 10,
    ) -> tuple[int, int, int]:
        """Count top-1/top-k matches on supervised next-token labels."""
        if logits is None:
            return 0, 0, 0

        shift_logits = logits[:, :-1, :].detach()
        shift_labels = labels[:, 1:]
        valid_mask = shift_labels != -100
        total = int(valid_mask.sum().item())
        if total == 0:
            return 0, 0, 0

        vocab_size = shift_logits.size(-1)
        k = min(int(top_k), vocab_size)
        valid_logits = shift_logits[valid_mask]
        valid_labels = shift_labels[valid_mask]
        topk_ids = torch.topk(valid_logits, k=k, dim=-1).indices
        top1_correct = int((topk_ids[:, 0] == valid_labels).sum().item())
        topk_correct = int(
            (topk_ids == valid_labels.unsqueeze(-1)).any(dim=-1).sum().item()
        )
        return top1_correct, topk_correct, total

    def _compute_weighted_uni_loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        uni_plan_mask: Optional[torch.Tensor],
        loss_uni_plan_weight: float,
        think_mask: Optional[torch.Tensor] = None,
        loss_uni_think_weight: float = 1.0,
    ) -> torch.Tensor:
        """Compute weighted token-level CE for unified stage.

        Think and layout-region tokens in assistant output are down/up-weighted
        independently; other supervised tokens keep weight 1.0.
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=None,
        )
        logits = outputs.logits
        if self._capture_logits_for_metrics:
            self._last_logits_for_metrics = logits.detach()

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        per_token_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(shift_labels)

        valid_mask = shift_labels != -100
        token_weights = torch.ones_like(per_token_loss)

        if uni_plan_mask is not None:
            shift_plan_mask = uni_plan_mask[:, 1:].bool()
            token_weights = torch.where(
                shift_plan_mask,
                torch.full_like(token_weights, float(loss_uni_plan_weight)),
                token_weights,
            )

        if think_mask is not None:
            shift_think_mask = think_mask[:, 1:].bool()
            token_weights = torch.where(
                shift_think_mask,
                torch.full_like(token_weights, float(loss_uni_think_weight)),
                token_weights,
            )

        weighted = per_token_loss * token_weights
        denom = (token_weights * valid_mask).sum().clamp_min(1.0)
        return (weighted * valid_mask).sum() / denom

    def _compute_weighted_plan_loss(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        layout_mask: Optional[torch.Tensor],
        layout_start_mask: Optional[torch.Tensor],
        loss_plan_layout_weight: float,
        loss_plan_boundary_weight: float,
        loss_plan_boundary_tokens: int,
    ) -> torch.Tensor:
        """Compute weighted token-level CE for plan training.

        Applies a general layout-span weight and, optionally, a stronger weight to
        the first N layout tokens beginning at the plan start position.
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=None,
        )
        logits = outputs.logits
        if self._capture_logits_for_metrics:
            self._last_logits_for_metrics = logits.detach()

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        per_token_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view_as(shift_labels)

        valid_mask = shift_labels != -100
        token_weights = torch.ones_like(per_token_loss)

        if layout_mask is not None:
            shift_layout_mask = layout_mask[:, 1:].bool()
            token_weights = torch.where(
                shift_layout_mask,
                torch.full_like(token_weights, float(loss_plan_layout_weight)),
                token_weights,
            )

        if (
            layout_start_mask is not None
            and loss_plan_boundary_tokens > 0
            and loss_plan_boundary_weight != 1.0
        ):
            shift_start_mask = layout_start_mask[:, 1:].bool()
            boundary_mask = shift_start_mask.clone()
            for offset in range(1, loss_plan_boundary_tokens):
                boundary_mask[:, offset:] |= shift_start_mask[:, :-offset]
            token_weights = torch.where(
                boundary_mask,
                torch.full_like(token_weights, float(loss_plan_boundary_weight)),
                token_weights,
            )

        weighted = per_token_loss * token_weights
        denom = (token_weights * valid_mask).sum().clamp_min(1.0)
        return (weighted * valid_mask).sum() / denom
