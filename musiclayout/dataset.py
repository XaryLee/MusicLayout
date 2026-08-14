"""
Dataset and collation for MusicLayout training on ACE-Step audio codes.

Loads training JSONL (from build_training_data.py) and produces tokenized
(input_ids, labels) pairs via format_chat.py for each task type.

Paper correspondence — ``Training Strategy`` (§Methodology): ``plan`` exposes
only the layout target for Stage 1, while ``layout2audio`` exposes only codes
after a gold layout for Stage 2. The interleaved sampler realizes the paper's
mixed Stage-2 objective without dropping a smaller task queue.
"""

from __future__ import annotations

import json
import logging
import random
from typing import Dict, List, Optional

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

from musiclayout.format_chat import build_training_features, IGNORE_ID

logger = logging.getLogger(__name__)


class ACEStepPlannerDataset(Dataset):
    """Map-style dataset for one task type.

    Each sample is pre-tokenized into (input_ids, labels) using the chat
    template with task-specific label masking.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer,
        task_type: str,
        split: str = "train",
        max_seq_len: int = 4096,
        semantic_plan_source: str = "gold",
        semantic_generated_plan_prob: float = 0.5,
        train_think_loss: bool = False,
        uni_train_think_loss: Optional[bool] = None,
        seed: int = 42,
    ):
        """
        Args:
            data_path: Path to acestep_training.jsonl.
            tokenizer: Extended Qwen3 tokenizer (with plan special tokens).
            task_type: "plan", "layout2audio", "semantic", "prompt2audio", or "uni".
            split: "train" or "dev".
            max_seq_len: Maximum sequence length.
        """
        self.tokenizer = tokenizer
        self.task_type = task_type
        self.max_seq_len = max_seq_len
        self.semantic_plan_source = semantic_plan_source
        self.semantic_generated_plan_prob = semantic_generated_plan_prob
        self.train_think_loss = train_think_loss
        self.uni_train_think_loss = uni_train_think_loss
        self.rng = random.Random(seed)

        # Load and filter records
        with open(data_path) as f:
            all_records = [json.loads(line) for line in f if line.strip()]

        self.records = [r for r in all_records if r.get("split", "train") == split]
        logger.info(
            f"ACEStepPlannerDataset({task_type}, {split}): "
            f"{len(self.records)} samples from {data_path}"
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        record = self.records[idx]

        plan_override = None
        cot_override = None
        if self.task_type == "semantic":
            plan_override, cot_override = self._choose_semantic_conditioning(record)

        features = build_training_features(
            record=record,
            tokenizer=self.tokenizer,
            task_type=self.task_type,
            max_seq_len=self.max_seq_len,
            plan_text_override=plan_override,
            cot_text_override=cot_override,
            train_think_loss=self._should_train_think_loss(),
        )
        return {
            "input_ids": features["input_ids"],
            "labels": features["labels"],
            "assistant_mask": features["assistant_mask"],
            "think_mask": features["think_mask"],
            "layout_mask": features["layout_mask"],
            "audio_mask": features["audio_mask"],
            "uni_plan_mask": features["uni_plan_mask"],
            "layout_start_mask": features["layout_start_mask"],
        }

    def _should_train_think_loss(self) -> bool:
        if self.task_type == "uni" and self.uni_train_think_loss is not None:
            return bool(self.uni_train_think_loss)
        return bool(self.train_think_loss)

    def _choose_semantic_conditioning(
        self, record: dict
    ) -> tuple[Optional[str], Optional[str]]:
        """Choose semantic-conditioning CoT/plan pair based on configured source."""
        gold_plan = record.get("plan_text")
        gold_cot = None
        generated_plans = _extract_generated_plan_candidates(record)
        generated_cot = _extract_generated_cot(record)

        if self.semantic_plan_source == "gold":
            return gold_plan, gold_cot
        if self.semantic_plan_source == "generated":
            return (
                generated_plans[0] if generated_plans else gold_plan,
                generated_cot,
            )
        if self.semantic_plan_source == "mixed":
            use_generated = bool(generated_plans) and (
                self.rng.random() < self.semantic_generated_plan_prob
            )
            if use_generated:
                return generated_plans[
                    self.rng.randrange(len(generated_plans))
                ], generated_cot
            return gold_plan, gold_cot

        raise ValueError(f"Unknown semantic_plan_source: {self.semantic_plan_source!r}")


def _extract_generated_cot(record: dict) -> Optional[str]:
    """Extract generated CoT text from known optional record fields."""
    for key in ["generated_cot_text", "predicted_cot_text", "generated_cot"]:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _extract_generated_plan_candidates(record: dict) -> List[str]:
    """Collect generated-plan candidates from known optional record fields."""
    candidates: List[str] = []
    single_value_keys = [
        "generated_plan_text",
        "generated_plan",
        "predicted_plan_text",
        "pred_plan_text",
    ]
    list_value_keys = [
        "generated_plan_candidates",
        "generated_plan_texts",
        "predicted_plan_candidates",
    ]

    for key in single_value_keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip() and value not in candidates:
            candidates.append(value)

    for key in list_value_keys:
        value = record.get(key)
        if isinstance(value, list):
            for item in value:
                if isinstance(item, str) and item.strip() and item not in candidates:
                    candidates.append(item)

    return candidates


def collate_fn(
    samples: List[Dict[str, torch.Tensor]], pad_token_id: int
) -> Dict[str, torch.Tensor]:
    """Collate samples into a padded batch.

    Args:
        samples: List of dicts with "input_ids" and "labels" tensors.
        pad_token_id: Token ID for padding input_ids.

    Returns:
        Batch dict with "input_ids", "attention_mask", "labels".
    """
    input_ids = pad_sequence(
        [s["input_ids"] for s in samples],
        batch_first=True,
        padding_value=pad_token_id,
    )
    labels = pad_sequence(
        [s["labels"] for s in samples],
        batch_first=True,
        padding_value=IGNORE_ID,
    )
    uni_plan_mask = pad_sequence(
        [s["uni_plan_mask"] for s in samples],
        batch_first=True,
        padding_value=False,
    )
    assistant_mask = pad_sequence(
        [s["assistant_mask"] for s in samples],
        batch_first=True,
        padding_value=False,
    )
    think_mask = pad_sequence(
        [s["think_mask"] for s in samples],
        batch_first=True,
        padding_value=False,
    )
    layout_mask = pad_sequence(
        [s["layout_mask"] for s in samples],
        batch_first=True,
        padding_value=False,
    )
    audio_mask = pad_sequence(
        [s["audio_mask"] for s in samples],
        batch_first=True,
        padding_value=False,
    )
    layout_start_mask = pad_sequence(
        [s["layout_start_mask"] for s in samples],
        batch_first=True,
        padding_value=False,
    )
    attention_mask = (input_ids != pad_token_id).long()

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "assistant_mask": assistant_mask,
        "think_mask": think_mask,
        "layout_mask": layout_mask,
        "audio_mask": audio_mask,
        "uni_plan_mask": uni_plan_mask,
        "layout_start_mask": layout_start_mask,
    }


def make_collate_fn(pad_token_id: int):
    """Create a collate function with the given pad_token_id."""

    def _collate(samples):
        return collate_fn(samples, pad_token_id)

    return _collate


class InterleavedMultiTaskSampler:
    """Alternates batches from multiple DataLoaders (plan, semantic).

    Used in stage 2 for multi-task training. Yields batches in round-robin
    order, stopping when the shortest loader is exhausted (min-size mode).
    """

    def __init__(self, loaders: Dict[str, DataLoader]):
        self.loaders = loaders
        self.task_names = list(loaders.keys())

    def __iter__(self):
        iterators = {name: iter(loader) for name, loader in self.loaders.items()}
        while True:
            for name in self.task_names:
                try:
                    batch = next(iterators[name])
                    yield name, batch
                except StopIteration:
                    return

    def __len__(self) -> int:
        return min(len(loader) for loader in self.loaders.values()) * len(self.loaders)
