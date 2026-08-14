"""
Inference pipeline: Plan generation -> Audio code generation -> (optional) DiT.

Two-step generation mirroring ACE-Step's existing flow:
  1. Generate Plan: prompt -> generate until </layout> -> parse CoT + plan
  2. Generate Codes: prompt + CoT + plan as assistant prefix -> continue generating audio codes
  3. (Optional) Feed to DiT: parse audio codes -> DiT -> WAV

Usage:
    # Plan-only generation (no ACE-Step model needed):
    python -m musiclayout.run_inference \
        --model-path checkpoints/musiclayout/stage2_best_dev_layout2audio_epochN \
        --caption "A 4/4 pop song at 120 BPM with verse, chorus, bridge" \
        --mode plan

    # Plan + codes generation:
    python -m musiclayout.run_inference \
        --model-path checkpoints/musiclayout/stage2_best_dev_layout2audio_epochN \
        --caption "A 4/4 pop song at 120 BPM with verse, chorus, bridge" \
        --mode codes \
        --duration 60

    # Full pipeline with DiT (requires ACE-Step):
    python -m musiclayout.run_inference \
        --model-path checkpoints/musiclayout/stage2_best_dev_layout2audio_epochN \
        --caption "A 4/4 pop song at 120 BPM with verse, chorus, bridge" \
        --mode full \
        --duration 60 \
        --acestep-root third_party/ACE-Step-1.5

Paper correspondence — ``Inference and Layout-Level Control`` (§Methodology):
the first continuation generates l from c; the second continues from c,l to
generate a; optional DiT decoding turns a into a waveform. The default decoder
constrains only outer tags, validates the completed MusicLayout, and never edits
model-produced CoT/layout text. Passing an edited valid layout replaces l only,
which implements the paper's pre-synthesis layout-level control experiment.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import yaml
from transformers import (
    LogitsProcessor,
)

from musiclayout.layout_lm import MusicLayoutLM
from musiclayout.format_chat import (
    CODES_INSTRUCTION,
    FULL_SEQUENCE_INSTRUCTION,
    LAYOUT2AUDIO_INSTRUCTION,
    build_chat_messages,
    get_system_instruction,
)

logger = logging.getLogger(__name__)


def _seed_everything(seed: int) -> None:
    """Seed the stochastic LM and DiT calls in one inference invocation."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

from musiclayout.schema import (
    INSTRUMENT_CATEGORY_ORDER,
    parse_layout_text,
    validate_layout_text,
)

_AUDIO_CODE_PREFIX = "<|audio_code_"
_AUDIO_CODE_SUFFIX = "|>"
_MAX_AUDIO_CODE = 63999
_PLAN_SCHEMA_LITERAL_TAGS = [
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
_ACE_ASCII_KEYSCALES = [
    f"{note}{accidental} {mode}"
    for note in ("A", "B", "C", "D", "E", "F", "G")
    for accidental in ("", "#", "b")
    for mode in ("major", "minor")
]
_ACE_COT_GENRE_CHOICES = [
    "instrumental",
    "electronic",
    "cinematic",
    "orchestral",
    "ambient",
    "pop",
    "rock",
    "jazz",
    "classical",
    "hip hop",
]
_ACE_COT_LANGUAGE_CHOICES = [
    "zxx",
    "instrumental",
    "en",
    "zh",
    "ja",
    "ko",
    "es",
    "fr",
    "de",
    "ru",
]
_ACE_COT_TIMESIGNATURE_CHOICES = ["2", "3", "4", "6"]
_LAYOUT_LABEL_CHOICES = [
    "intro",
    "verse",
    "prechorus",
    "chorus",
    "bridge",
    "breakdown",
    "outro",
    "transition",
    "hook",
    "solo",
    "build",
]
_LAYOUT_TEXTURE_CHOICES = [
    "layered",
    "rhythm_driven",
    "melodic_front",
    "harmonic_bed",
    "percussive",
    "build_up",
    "sparse_pulse",
    "lead_front",
    "contrast",
    "other",
]
_LAYOUT_CHANGE_CHOICES = ["entry", "continuation", "lift", "drop", "contrast", "outro"]
_LAYOUT_FAM_ROLE_CHOICES = [
    "intro_anchor",
    "primary_repeat",
    "secondary_repeat",
    "adjacent_variant",
    "outro_anchor",
    "unique",
]
_LAYOUT_VARIATION_CHOICES = ["unique", "same", "light_var", "strong_var"]
_LAYOUT_REGISTER_CHOICES = ["low", "mid", "high"]
_LAYOUT_DENSITY_CHOICES = ["sparse", "med", "dense"]
_LAYOUT_ENERGY_CHOICES = ["low", "med", "high"]


class _BlockTokenIdsProcessor(LogitsProcessor):
    """Prevent a generation phase from emitting a blocked token subset."""

    def __init__(self, blocked_token_ids: Sequence[int]):
        self.blocked_token_ids = sorted(
            {int(token_id) for token_id in blocked_token_ids}
        )

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        if not self.blocked_token_ids:
            return scores
        scores[:, self.blocked_token_ids] = float("-inf")
        return scores


def _trim_after_tag(text: str, closing_tag: str) -> str:
    """Trim text at the first occurrence of closing_tag (inclusive)."""
    end = text.find(closing_tag)
    if end == -1:
        return text
    return text[: end + len(closing_tag)]


def _ends_with_sequence(token_ids: Sequence[int], sequence: Sequence[int]) -> bool:
    """Return whether token_ids ends with sequence."""
    if not sequence:
        return False
    if len(token_ids) < len(sequence):
        return False
    return list(token_ids[-len(sequence) :]) == list(sequence)


def _apply_whitelist_inplace(
    scores: torch.FloatTensor,
    allowed_token_ids: Iterable[int],
) -> torch.FloatTensor:
    """ACE-style whitelist masking: every non-allowed token becomes impossible."""
    vocab_size = int(scores.shape[-1])
    allowed = sorted(
        {
            int(token_id)
            for token_id in allowed_token_ids
            if 0 <= int(token_id) < vocab_size
        }
    )
    if not allowed:
        scores[:] = float("-inf")
        return scores

    original = scores.clone()
    scores[:] = float("-inf")
    scores[:, allowed] = original[:, allowed]
    allowed_scores = scores[:, allowed]
    rows_without_finite_allowed = ~torch.isfinite(allowed_scores).any(dim=1)
    if rows_without_finite_allowed.any():
        scores[rows_without_finite_allowed.unsqueeze(1).expand_as(scores)] = float("-inf")
        row_indices = rows_without_finite_allowed.nonzero(as_tuple=False).flatten()
        scores[row_indices[:, None], torch.tensor(allowed, device=scores.device)] = 0.0
    return scores


def _force_token_id(scores: torch.FloatTensor, token_id: int) -> torch.FloatTensor:
    """Force exactly one token id for the next decoding step."""
    return _apply_whitelist_inplace(scores, [int(token_id)])


def _tokens_starting_forbidden_sequence(
    generated_ids: Sequence[int], forbidden_sequences: Sequence[Sequence[int]]
) -> List[int]:
    """Return next-token ids that would continue or complete forbidden sequences.

    This is sequence-based rather than string-based so it remains correct when
    delimiters such as ``</think>`` are split into multiple tokenizer pieces.
    """
    blocked: List[int] = []
    generated = list(generated_ids)
    for sequence in forbidden_sequences:
        seq = list(sequence)
        if not seq:
            continue
        if len(seq) == 1:
            blocked.append(int(seq[0]))
            continue
        max_prefix = min(len(seq) - 1, len(generated))
        for prefix_len in range(max_prefix, -1, -1):
            if prefix_len == 0:
                continue
            if prefix_len and generated[-prefix_len:] != seq[:prefix_len]:
                continue
            blocked.append(int(seq[prefix_len]))
            break
    return blocked


class _PlanPhaseFSM:
    """Small explicit FSM for constrained plan decoding.

    Enforced structure:
      <think> ... </think><layout> ... </layout>
    """

    def __init__(self, tokenizer):
        self._think_open_ids = tokenizer.encode("<think>", add_special_tokens=False)
        self._think_close_ids = tokenizer.encode("</think>", add_special_tokens=False)
        self._layout_open_ids = tokenizer.encode("<layout>", add_special_tokens=False)
        self._layout_close_ids = tokenizer.encode("</layout>", add_special_tokens=False)
        if (
            not self._think_open_ids
            or not self._think_close_ids
            or not self._layout_open_ids
            or not self._layout_close_ids
        ):
            raise ValueError("Failed to resolve plan tag ids for constrained decoding.")

        self.phase = "force_think_open"
        self._forced_progress = 0
        self._generated_ids: List[int] = []

    @property
    def done(self) -> bool:
        return self.phase == "done"

    def apply(
        self,
        scores: torch.FloatTensor,
        blocked_token_ids: Sequence[int],
    ) -> torch.FloatTensor:
        """Apply forced-token and blocked-token constraints for current phase."""
        if self.phase == "force_think_open":
            forced_id = int(self._think_open_ids[self._forced_progress])
            constrained = torch.full_like(scores, float("-inf"))
            constrained[:, forced_id] = scores[:, forced_id]
            return constrained
        if self.phase == "force_layout_open":
            forced_id = int(self._layout_open_ids[self._forced_progress])
            constrained = torch.full_like(scores, float("-inf"))
            constrained[:, forced_id] = scores[:, forced_id]
            return constrained

        if blocked_token_ids:
            scores[:, list(blocked_token_ids)] = float("-inf")
        return scores

    def update_state(self, token_id: int) -> None:
        """Advance FSM state using the just-generated token id."""
        token_id = int(token_id)
        self._generated_ids.append(token_id)

        if self.phase == "force_think_open":
            expected = int(self._think_open_ids[self._forced_progress])
            if token_id != expected:
                raise ValueError(
                    "Illegal plan decoding: failed to emit required <think> prefix."
                )
            self._forced_progress += 1
            if self._forced_progress >= len(self._think_open_ids):
                self.phase = "think_body"
                self._forced_progress = 0
            return

        if self.phase == "think_body":
            if _ends_with_sequence(self._generated_ids, self._layout_open_ids):
                raise ValueError(
                    "Illegal plan decoding: <layout> appeared before </think>."
                )
            if _ends_with_sequence(self._generated_ids, self._think_close_ids):
                self.phase = "force_layout_open"
                self._forced_progress = 0
            return

        if self.phase == "force_layout_open":
            expected = int(self._layout_open_ids[self._forced_progress])
            if token_id != expected:
                raise ValueError(
                    "Illegal plan decoding: expected immediate <layout> after </think>."
                )
            self._forced_progress += 1
            if self._forced_progress >= len(self._layout_open_ids):
                self.phase = "layout_body"
                self._forced_progress = 0
            return

        if self.phase == "layout_body":
            if _ends_with_sequence(self._generated_ids, self._layout_close_ids):
                self.phase = "done"
            return

        if self.phase == "done":
            return

        raise RuntimeError(f"Unexpected plan FSM phase: {self.phase!r}")


class _PlanConstrainedLogitsProcessor(LogitsProcessor):
    """FSM constrained processor for ``<think>`` + ``<layout>`` plan decoding.

    This mirrors the original ACE-Step inference pattern: a logits processor owns
    the generation state, masks invalid token classes to ``-inf``, whitelists
    forced transition tokens, and advances state after each sampled token.
    """

    def __init__(
        self,
        tokenizer,
        *,
        max_new_tokens: int,
        max_think_tokens: int = 256,
        min_layout_body_tokens: int = 1,
        layout_close_margin_tokens: int = 0,
        cot_schema_text: Optional[str] = None,
        cot_schema_program: Optional[Sequence[Tuple[str, object]]] = None,
        layout_schema_text: Optional[str] = None,
        layout_schema_program: Optional[Sequence[Tuple[str, object]]] = None,
    ):
        self.tokenizer = tokenizer
        self.max_new_tokens = int(max_new_tokens)
        self.max_think_tokens = int(max_think_tokens)
        self.min_layout_body_tokens = int(min_layout_body_tokens)
        self.layout_close_margin_tokens = int(layout_close_margin_tokens)

        self.think_open_ids = self._resolve_tag_ids("<think>")
        self.think_close_ids = self._resolve_tag_ids("</think>")
        self.layout_open_ids = self._resolve_tag_ids("<layout>")
        self.layout_close_ids = self._resolve_tag_ids("</layout>")
        self.cot_schema_ids = self._resolve_cot_schema_ids(cot_schema_text)
        self.cot_schema_steps = self._resolve_layout_schema_steps(cot_schema_program)
        self.layout_schema_ids = self._resolve_layout_schema_ids(layout_schema_text)
        self.layout_schema_steps = self._resolve_layout_schema_steps(
            layout_schema_program
        )
        self._schema_step_index = 0
        self._choice_candidates: Optional[List[List[int]]] = None
        self._choice_progress = 0
        self._branch_cursors: Optional[List[Dict[str, object]]] = None
        self._active_schema_scope = "layout"
        self._validate_token_budget()

        self.phase = "force_think_open"
        self._forced_queue: List[int] = list(self.think_open_ids)
        self.generated_ids: List[int] = []
        self.think_body_tokens = 0
        self.layout_body_tokens = 0

        self.blocked_token_ids = set(_build_plan_blocked_token_ids(tokenizer))
        self._tag_token_ids = set(
            self.think_open_ids
            + self.think_close_ids
            + self.layout_open_ids
            + self.layout_close_ids
            + self._resolve_schema_tag_token_ids()
        )
        self.blocked_token_ids -= self._tag_token_ids

    def _resolve_tag_ids(self, tag: str) -> List[int]:
        token_ids = self.tokenizer.encode(tag, add_special_tokens=False)
        if not token_ids:
            raise ValueError(f"Failed to resolve plan tag ids for {tag!r}.")
        return [int(token_id) for token_id in token_ids]

    def _resolve_layout_schema_ids(self, layout_schema_text: Optional[str]) -> List[int]:
        """Resolve a full schema body forced after ``<layout>``.

        The text must not include the opening ``<layout>`` because that tag is
        already controlled by the outer plan FSM. It may and usually should
        include the closing ``</layout>``.
        """
        if not layout_schema_text:
            return []
        if "<layout>" in layout_schema_text:
            raise ValueError("layout_schema_text must not include <layout>.")
        token_ids = self.tokenizer.encode(layout_schema_text, add_special_tokens=False)
        if not token_ids:
            raise ValueError("Failed to resolve schema-aware layout ids.")
        return [int(token_id) for token_id in token_ids]

    def _resolve_cot_schema_ids(self, cot_schema_text: Optional[str]) -> List[int]:
        """Resolve a fixed CoT body emitted immediately after ``<think>``."""
        if not cot_schema_text:
            return []
        if "<think>" in cot_schema_text or "</think>" in cot_schema_text:
            raise ValueError("cot_schema_text must not include think tags.")
        if "<layout>" in cot_schema_text or "</layout>" in cot_schema_text:
            raise ValueError("cot_schema_text must not include layout tags.")
        token_ids = self.tokenizer.encode(cot_schema_text, add_special_tokens=False)
        if not token_ids:
            raise ValueError("Failed to resolve schema-aware CoT ids.")
        return [int(token_id) for token_id in token_ids]

    def _resolve_layout_schema_steps(
        self,
        layout_schema_program: Optional[Sequence[Tuple[str, object]]],
    ) -> List[Tuple[str, object]]:
        if not layout_schema_program:
            return []
        steps: List[Tuple[str, object]] = []
        for kind, payload in layout_schema_program:
            if kind == "force":
                text = str(payload)
                if "<layout>" in text:
                    raise ValueError("layout schema force steps must not include <layout>.")
                token_ids = self.tokenizer.encode(text, add_special_tokens=False)
                if token_ids:
                    steps.append(("force", [int(token_id) for token_id in token_ids]))
                continue
            if kind == "choice":
                options = [str(option) for option in payload]
                candidates = [
                    [int(token_id) for token_id in self.tokenizer.encode(option, add_special_tokens=False)]
                    for option in options
                ]
                candidates = [candidate for candidate in candidates if candidate]
                if not candidates:
                    raise ValueError("Schema choice step has no tokenizable candidates.")
                self._reject_prefix_candidates(candidates)
                steps.append(("choice", candidates))
                continue
            if kind == "branch":
                branches: List[List[Tuple[str, object]]] = []
                for branch in payload:  # type: ignore[union-attr]
                    branch_steps = self._resolve_layout_schema_steps(branch)
                    if branch_steps:
                        branches.append(branch_steps)
                if not branches:
                    raise ValueError("Schema branch step has no tokenizable branches.")
                steps.append(("branch", branches))
                continue
            if kind == "dynamic":
                controller = payload
                if not hasattr(controller, "bind_tokenizer"):
                    raise ValueError("Dynamic schema step must expose bind_tokenizer().")
                controller.bind_tokenizer(self.tokenizer)
                steps.append(("dynamic", controller))
                continue
            raise ValueError(f"Unknown schema program step kind: {kind!r}")
        return steps

    @staticmethod
    def _reject_prefix_candidates(candidates: Sequence[Sequence[int]]) -> None:
        for left_index, left in enumerate(candidates):
            left_ids = list(left)
            for right_index, right in enumerate(candidates):
                if left_index == right_index:
                    continue
                right_ids = list(right)
                if len(left_ids) < len(right_ids) and right_ids[: len(left_ids)] == left_ids:
                    raise ValueError(
                        "Schema choice candidates must not be token-prefix ambiguous."
                    )

    def _resolve_schema_tag_token_ids(self) -> List[int]:
        token_ids: List[int] = []
        for tag in _PLAN_SCHEMA_LITERAL_TAGS:
            token_ids.extend(self.tokenizer.encode(tag, add_special_tokens=False))
        return [int(token_id) for token_id in token_ids]

    def _validate_token_budget(self) -> None:
        forced_minimum = len(self.think_open_ids) + self._tokens_required_after_think()
        if self.max_new_tokens < forced_minimum:
            raise ValueError(
                f"max_new_tokens={self.max_new_tokens} is too small for constrained "
                f"plan decoding; need at least {forced_minimum} tokens."
            )

    def _tokens_required_after_think(self) -> int:
        total = len(self.think_close_ids) + len(self.layout_open_ids)
        total += len(self.cot_schema_ids)
        if self.cot_schema_steps:
            total += self._schema_steps_token_budget_for(self.cot_schema_steps)
        if self.layout_schema_steps:
            total += self._schema_steps_token_budget()
        elif self.layout_schema_ids:
            total += len(self.layout_schema_ids)
        else:
            total += self.min_layout_body_tokens + len(self.layout_close_ids)
        return total

    def _schema_steps_token_budget(self) -> int:
        return self._schema_steps_token_budget_for(self.layout_schema_steps)

    def _schema_steps_token_budget_for(
        self, steps: Sequence[Tuple[str, object]]
    ) -> int:
        total = 0
        for kind, payload in steps:
            if kind == "force":
                total += len(payload)  # type: ignore[arg-type]
            elif kind == "choice":
                candidates = payload  # type: ignore[assignment]
                total += max(len(candidate) for candidate in candidates)
            elif kind == "branch":
                branches = payload  # type: ignore[assignment]
                total += max(self._schema_steps_token_budget_for(branch) for branch in branches)
            elif kind == "dynamic":
                total += int(payload.token_budget())  # type: ignore[union-attr]
            else:
                raise ValueError(f"Unknown resolved schema step kind: {kind!r}")
        return total

    @property
    def done(self) -> bool:
        return self.phase == "done"

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        if self.done:
            return self._force_stop(scores)

        if self._forced_queue:
            return _force_token_id(scores, self._forced_queue[0])

        scores = scores.clone()
        self._apply_common_blocks(scores)

        if self.phase == "think_body":
            if self._must_close_think():
                self._forced_queue = list(self.think_close_ids)
                return _force_token_id(scores, self._forced_queue[0])
            self._block_forbidden_sequences(
                scores,
                [self.think_open_ids, self.layout_open_ids, self.layout_close_ids],
            )
            return scores

        if self.phase == "layout_body":
            if self.layout_schema_steps:
                self.phase = "force_layout_schema"
                return self._advance_and_score_schema(scores)
            if self.layout_schema_ids:
                self.phase = "force_layout_schema"
                self._forced_queue = list(self.layout_schema_ids)
                return _force_token_id(scores, self._forced_queue[0])
            if self._must_close_layout():
                self._forced_queue = list(self.layout_close_ids)
                return _force_token_id(scores, self._forced_queue[0])
            self._block_forbidden_sequences(
                scores,
                [self.think_open_ids, self.think_close_ids, self.layout_open_ids],
            )
            return scores

        if self.phase == "force_cot_schema":
            if self._choice_candidates:
                return self._score_schema_choice(scores)
            return self._advance_and_score_schema(scores)

        if self.phase == "force_layout_schema":
            if self._branch_cursors:
                return self._score_schema_branch(scores)
            if self._choice_candidates:
                return self._score_schema_choice(scores)
            if self._schema_step_index < len(self.layout_schema_steps):
                kind, payload = self.layout_schema_steps[self._schema_step_index]
                if kind == "dynamic":
                    return self._score_dynamic_schema(scores, payload)
            return self._advance_and_score_schema(scores)

        raise RuntimeError(f"Unexpected plan processor phase: {self.phase!r}")

    def _apply_common_blocks(self, scores: torch.FloatTensor) -> None:
        forced_allowed = set(self._forced_queue)
        blocked = sorted(self.blocked_token_ids - forced_allowed)
        if blocked:
            scores[:, blocked] = float("-inf")

    def _block_forbidden_sequences(
        self, scores: torch.FloatTensor, forbidden_sequences: Sequence[Sequence[int]]
    ) -> None:
        blocked = set(
            _tokens_starting_forbidden_sequence(
                self.generated_ids,
                forbidden_sequences,
            )
        )
        if blocked:
            scores[:, sorted(blocked)] = float("-inf")

    def _force_stop(self, scores: torch.FloatTensor) -> torch.FloatTensor:
        stop_ids = []
        if self.tokenizer.eos_token_id is not None:
            stop_ids.append(int(self.tokenizer.eos_token_id))
        im_end_token_id = _resolve_single_token_id(self.tokenizer, "<|im_end|>")
        if im_end_token_id is not None:
            stop_ids.append(im_end_token_id)
        if not stop_ids:
            return scores
        return _apply_whitelist_inplace(scores, stop_ids)

    def _must_close_think(self) -> bool:
        remaining = self.max_new_tokens - len(self.generated_ids)
        reserved_after_think = self._tokens_required_after_think()
        return (
            self.think_body_tokens >= self.max_think_tokens
            or remaining <= reserved_after_think
        )

    def _must_close_layout(self) -> bool:
        remaining = self.max_new_tokens - len(self.generated_ids)
        return (
            self.layout_body_tokens >= self.min_layout_body_tokens
            and remaining <= len(self.layout_close_ids) + self.layout_close_margin_tokens
        )

    def update_state(self, token_id: int) -> None:
        token_id = int(token_id)
        self.generated_ids.append(token_id)

        if self._forced_queue:
            expected = self._forced_queue.pop(0)
            if token_id != expected:
                raise ValueError(
                    f"Illegal plan decoding: expected forced token {expected}, got {token_id}."
                )
            self._advance_after_forced_token()
            return

        if self.phase == "think_body":
            self.think_body_tokens += 1
            if _ends_with_sequence(self.generated_ids, self.think_close_ids):
                self.phase = "force_layout_open"
                self._forced_queue = list(self.layout_open_ids)
            return

        if self.phase == "layout_body":
            self.layout_body_tokens += 1
            if _ends_with_sequence(self.generated_ids, self.layout_close_ids):
                self.phase = "done"
            return

        if self.phase == "force_cot_schema":
            if self._schema_step_index < len(self.cot_schema_steps):
                kind, payload = self.cot_schema_steps[self._schema_step_index]
                if kind == "dynamic":
                    self._update_dynamic_schema(token_id, payload)
                    return
            self._update_schema_choice(token_id)
            return

        if self.phase == "force_layout_schema":
            if self._branch_cursors:
                self._update_schema_branch(token_id)
                return
            if self._schema_step_index < len(self.layout_schema_steps):
                kind, payload = self.layout_schema_steps[self._schema_step_index]
                if kind == "dynamic":
                    self._update_dynamic_schema(token_id, payload)
                    return
            self._update_schema_choice(token_id)
            return

        if self.done:
            return

        raise RuntimeError(f"Unexpected plan processor phase: {self.phase!r}")

    def _advance_after_forced_token(self) -> None:
        if self._forced_queue:
            return
        if _ends_with_sequence(self.generated_ids, self.think_open_ids):
            if self.cot_schema_steps:
                self.phase = "force_cot_schema"
                self._active_schema_scope = "cot"
                self._schema_step_index = 0
            elif self.cot_schema_ids:
                self.phase = "force_cot_schema"
                self._forced_queue = list(self.cot_schema_ids)
            else:
                self.phase = "think_body"
            return
        if self.phase == "force_cot_schema" and not self.cot_schema_steps:
            self.phase = "force_layout_open"
            self._active_schema_scope = "layout"
            self._schema_step_index = 0
            self._forced_queue = list(self.think_close_ids)
            return
        if _ends_with_sequence(self.generated_ids, self.think_close_ids):
            self.phase = "force_layout_open"
            self._forced_queue = list(self.layout_open_ids)
            return
        if _ends_with_sequence(self.generated_ids, self.layout_open_ids):
            self.phase = "layout_body"
            return
        if _ends_with_sequence(self.generated_ids, self.layout_close_ids):
            self.phase = "done"

        if self.phase in {"force_layout_schema", "force_cot_schema"}:
            if _ends_with_sequence(self.generated_ids, self.layout_close_ids):
                self.phase = "done"
                return
            self._schema_step_index += 1

    def _advance_and_score_schema(self, scores: torch.FloatTensor) -> torch.FloatTensor:
        steps = self.cot_schema_steps if self._active_schema_scope == "cot" else self.layout_schema_steps
        while self._schema_step_index < len(steps):
            kind, payload = steps[self._schema_step_index]
            if kind == "force":
                self._forced_queue = list(payload)  # type: ignore[arg-type]
                return _force_token_id(scores, self._forced_queue[0])
            if kind == "choice":
                self._choice_candidates = [list(candidate) for candidate in payload]  # type: ignore[union-attr]
                self._choice_progress = 0
                return self._score_schema_choice(scores)
            if kind == "branch":
                self._branch_cursors = [
                    {
                        "steps": branch,
                        "step_index": 0,
                        "force_ids": None,
                        "force_progress": 0,
                        "choice_candidates": None,
                        "choice_progress": 0,
                    }
                    for branch in payload  # type: ignore[union-attr]
                ]
                return self._score_schema_branch(scores)
            if kind == "dynamic":
                return self._score_dynamic_schema(scores, payload)
            raise ValueError(f"Unknown resolved schema step kind: {kind!r}")
        if self._active_schema_scope == "cot":
            self.phase = "force_layout_open"
            self._active_schema_scope = "layout"
            self._schema_step_index = 0
            self._forced_queue = list(self.think_close_ids)
            return _force_token_id(scores, self._forced_queue[0])
        self.phase = "done"
        return self._force_stop(scores)

    def _score_dynamic_schema(
        self, scores: torch.FloatTensor, controller: object
    ) -> torch.FloatTensor:
        if controller.done:
            self._schema_step_index += 1
            return self._advance_and_score_schema(scores)
        try:
            allowed = controller.allowed_token_ids(scores)
        except TypeError:
            allowed = controller.allowed_token_ids()
        if controller.done:
            self._schema_step_index += 1
            return self._advance_and_score_schema(scores)
        if not allowed:
            raise ValueError("Dynamic schema step exposed no legal next tokens.")
        return _apply_whitelist_inplace(scores, allowed)

    def _update_dynamic_schema(self, token_id: int, controller: object) -> None:
        controller.update_state(int(token_id))
        if controller.done:
            self._schema_step_index += 1

    def _score_schema_choice(self, scores: torch.FloatTensor) -> torch.FloatTensor:
        if not self._choice_candidates:
            return self._advance_and_score_schema(scores)
        allowed = {
            candidate[self._choice_progress]
            for candidate in self._choice_candidates
            if self._choice_progress < len(candidate)
        }
        return _apply_whitelist_inplace(scores, allowed)

    def _update_schema_choice(self, token_id: int) -> None:
        if not self._choice_candidates:
            return
        matching = [
            candidate
            for candidate in self._choice_candidates
            if self._choice_progress < len(candidate)
            and int(candidate[self._choice_progress]) == int(token_id)
        ]
        if not matching:
            raise ValueError("Illegal schema decoding: token not in active field choices.")
        self._choice_progress += 1
        complete = [candidate for candidate in matching if len(candidate) == self._choice_progress]
        incomplete = [candidate for candidate in matching if len(candidate) > self._choice_progress]
        if complete:
            self._choice_candidates = None
            self._choice_progress = 0
            self._schema_step_index += 1
        else:
            self._choice_candidates = incomplete

    def _score_schema_branch(self, scores: torch.FloatTensor) -> torch.FloatTensor:
        if not self._branch_cursors:
            return self._advance_and_score_schema(scores)
        allowed = set()
        active_cursors: List[Dict[str, object]] = []
        for cursor in self._branch_cursors:
            cursor_allowed = self._branch_cursor_allowed_tokens(cursor)
            if cursor_allowed:
                allowed.update(cursor_allowed)
                active_cursors.append(cursor)
        if not active_cursors:
            self._branch_cursors = None
            self._schema_step_index += 1
            return self._advance_and_score_schema(scores)
        self._branch_cursors = active_cursors
        return _apply_whitelist_inplace(scores, allowed)

    def _branch_cursor_allowed_tokens(self, cursor: Dict[str, object]) -> set[int]:
        steps = cursor["steps"]  # type: ignore[assignment]
        while int(cursor["step_index"]) < len(steps):
            kind, payload = steps[int(cursor["step_index"])]
            if kind == "force":
                force_ids = cursor.get("force_ids")
                if force_ids is None:
                    cursor["force_ids"] = list(payload)
                    cursor["force_progress"] = 0
                    force_ids = cursor["force_ids"]
                return {int(force_ids[int(cursor["force_progress"])])}  # type: ignore[index]
            if kind == "choice":
                candidates = cursor.get("choice_candidates")
                if candidates is None:
                    cursor["choice_candidates"] = [list(candidate) for candidate in payload]
                    cursor["choice_progress"] = 0
                    candidates = cursor["choice_candidates"]
                progress = int(cursor["choice_progress"])
                return {
                    int(candidate[progress])
                    for candidate in candidates  # type: ignore[union-attr]
                    if progress < len(candidate)
                }
            raise ValueError("Nested schema branches are not supported.")
        return set()

    def _update_schema_branch(self, token_id: int) -> None:
        if not self._branch_cursors:
            return
        matching: List[Dict[str, object]] = []
        branch_completed = False
        for cursor in self._branch_cursors:
            if int(token_id) not in self._branch_cursor_allowed_tokens(cursor):
                continue
            self._advance_branch_cursor(cursor, token_id)
            if self._branch_cursor_done(cursor):
                branch_completed = True
            else:
                matching.append(cursor)
        if branch_completed:
            self._branch_cursors = None
            self._schema_step_index += 1
            return
        if not matching:
            raise ValueError("Illegal schema decoding: token not in active branches.")
        self._branch_cursors = matching

    def _branch_cursor_done(self, cursor: Dict[str, object]) -> bool:
        steps = cursor["steps"]  # type: ignore[assignment]
        return int(cursor["step_index"]) >= len(steps)

    def _advance_branch_cursor(self, cursor: Dict[str, object], token_id: int) -> None:
        steps = cursor["steps"]  # type: ignore[assignment]
        if int(cursor["step_index"]) >= len(steps):
            return
        kind, payload = steps[int(cursor["step_index"])]
        if kind == "force":
            force_ids = cursor.get("force_ids")
            if force_ids is None:
                cursor["force_ids"] = list(payload)
                cursor["force_progress"] = 0
                force_ids = cursor["force_ids"]
            progress = int(cursor["force_progress"])
            expected = int(force_ids[progress])  # type: ignore[index]
            if int(token_id) != expected:
                raise ValueError("Illegal schema branch decoding: forced token mismatch.")
            progress += 1
            if progress >= len(force_ids):  # type: ignore[arg-type]
                cursor["force_ids"] = None
                cursor["force_progress"] = 0
                cursor["step_index"] = int(cursor["step_index"]) + 1
            else:
                cursor["force_progress"] = progress
            return
        if kind == "choice":
            candidates = cursor.get("choice_candidates")
            if candidates is None:
                candidates = [list(candidate) for candidate in payload]
                cursor["choice_candidates"] = candidates
                cursor["choice_progress"] = 0
            progress = int(cursor["choice_progress"])
            matching = [
                candidate
                for candidate in candidates  # type: ignore[union-attr]
                if progress < len(candidate) and int(candidate[progress]) == int(token_id)
            ]
            if not matching:
                raise ValueError("Illegal schema branch decoding: choice token mismatch.")
            progress += 1
            complete = [candidate for candidate in matching if len(candidate) == progress]
            incomplete = [candidate for candidate in matching if len(candidate) > progress]
            if complete:
                cursor["choice_candidates"] = None
                cursor["choice_progress"] = 0
                cursor["step_index"] = int(cursor["step_index"]) + 1
            else:
                cursor["choice_candidates"] = incomplete
                cursor["choice_progress"] = progress
            return
        raise ValueError("Nested schema branches are not supported.")


class _DynamicLayoutSchemaController:
    """Stateful MusicLayout-body FSM.

    The controller constrains syntax, cross-references, integer monotonic time,
    and enum vocabularies. Musical details remain sampled from the model at
    each choice point.
    """

    def __init__(self, *, duration_sec: Optional[float] = None):
        duration = int(round(float(duration_sec or 120.0)))
        self.duration = max(1, duration)
        self.min_segment_seconds = 5 if self.duration >= 20 else 1
        self.max_role_entries = 5
        self.tokenizer = None
        self.done = False
        self._forced_queue: List[int] = []
        self._choice_candidates: Optional[List[Dict[str, object]]] = None
        self._choice_progress = 0
        self._choice_callback = None
        self._phase = "family_block"
        self._mark_done_after_force = False
        self.segment_count = 0
        self.segment_families: List[str] = []
        self.segment_index = 0
        self.current_start = 0
        self.current_end = 0
        self.current_role_entries = 0

    def bind_tokenizer(self, tokenizer) -> None:
        self.tokenizer = tokenizer

    def token_budget(self) -> int:
        return 1

    def allowed_token_ids(self) -> set[int]:
        self._prepare_next_action()
        if self._forced_queue:
            return {int(self._forced_queue[0])}
        if self._choice_candidates:
            return {
                int(candidate["ids"][self._choice_progress])  # type: ignore[index]
                for candidate in self._choice_candidates
                if self._choice_progress < len(candidate["ids"])  # type: ignore[arg-type]
            }
        return set()

    def update_state(self, token_id: int) -> None:
        token_id = int(token_id)
        if self._forced_queue:
            expected = int(self._forced_queue.pop(0))
            if token_id != expected:
                raise ValueError("Illegal dynamic MusicLayout schema decoding: forced mismatch.")
            if not self._forced_queue and self._mark_done_after_force:
                self.done = True
            return

        if not self._choice_candidates:
            raise ValueError("Illegal dynamic MusicLayout schema decoding: no active choice.")

        matching = [
            candidate
            for candidate in self._choice_candidates
            if self._choice_progress < len(candidate["ids"])  # type: ignore[arg-type]
            and int(candidate["ids"][self._choice_progress]) == token_id  # type: ignore[index]
        ]
        if not matching:
            raise ValueError("Illegal dynamic MusicLayout schema decoding: choice mismatch.")

        self._choice_progress += 1
        complete = [
            candidate
            for candidate in matching
            if len(candidate["ids"]) == self._choice_progress  # type: ignore[arg-type]
        ]
        incomplete = [
            candidate
            for candidate in matching
            if len(candidate["ids"]) > self._choice_progress  # type: ignore[arg-type]
        ]
        if complete:
            selected = complete[0]
            callback = self._choice_callback
            self._choice_candidates = None
            self._choice_progress = 0
            self._choice_callback = None
            if callback is not None:
                callback(selected["value"])
        else:
            self._choice_candidates = incomplete

    def _prepare_next_action(self) -> None:
        while (
            not self.done
            and not self._forced_queue
            and self._choice_candidates is None
        ):
            if self._phase == "family_block":
                self._choose_family_block()
            elif self._phase == "segment_open":
                self._force(f"<seg> id=s{self.segment_index} time={self.current_start}-")
                self._phase = "time_end"
            elif self._phase == "time_end":
                self._choose_time_end()
            elif self._phase == "label":
                self._choose(
                    _layout_label_choices_for_position(self.segment_index, self.segment_count),
                    self._after_label,
                )
            elif self._phase == "texture":
                self._choose(
                    _texture_choices_for_position(self.segment_index, self.segment_count),
                    self._after_texture,
                )
            elif self._phase == "change":
                self._choose(
                    _layout_change_choices_for_position(self.segment_index, self.segment_count),
                    self._after_change,
                )
            elif self._phase == "fam_role":
                self._choose(
                    _fam_role_choices_for_position(self.segment_index, self.segment_count),
                    self._after_fam_role,
                )
            elif self._phase == "variation":
                self._choose(
                    _variation_choices_for_position(self.segment_index, self.segment_count),
                    self._after_variation,
                )
            elif self._phase == "repeat":
                self._choose(["true", "false"], self._after_repeat)
            elif self._phase == "role_instrument":
                self._choose(
                    [f"{name}:" for name in INSTRUMENT_CATEGORY_ORDER],
                    self._after_role_instrument,
                )
            elif self._phase == "role_register":
                self._choose(
                    [f"{value}:" for value in _LAYOUT_REGISTER_CHOICES],
                    self._after_role_register,
                )
            elif self._phase == "role_density":
                self._choose(
                    [f"{value}:" for value in _LAYOUT_DENSITY_CHOICES],
                    self._after_role_density,
                )
            elif self._phase == "role_energy":
                self._choose(_LAYOUT_ENERGY_CHOICES, self._after_role_energy)
            elif self._phase == "role_separator":
                self._choose_role_separator()
            elif self._phase == "layout_close":
                self._force("</segments>\n</layout>")
                self._mark_done_after_force = True
            else:
                raise RuntimeError(f"Unexpected dynamic musiclayout phase: {self._phase!r}")

    def _force(self, text: str) -> None:
        token_ids = self._encode(text)
        if not token_ids:
            raise ValueError(f"Dynamic MusicLayout schema force text is not tokenizable: {text!r}")
        self._forced_queue = token_ids

    def _choose(self, options: Sequence[str], callback) -> None:
        candidates = []
        for option in options:
            token_ids = self._encode(option)
            if token_ids:
                candidates.append({"ids": token_ids, "value": option})
        if not candidates:
            raise ValueError("Dynamic MusicLayout schema choice has no tokenizable options.")
        self._choice_candidates = candidates
        self._choice_progress = 0
        self._choice_callback = callback

    def _encode(self, text: str) -> List[int]:
        if self.tokenizer is None:
            raise RuntimeError("Dynamic MusicLayout schema controller is not bound to a tokenizer.")
        return [int(token_id) for token_id in self.tokenizer.encode(text, add_special_tokens=False)]

    def _choose_family_block(self) -> None:
        options: List[Tuple[str, Tuple[int, List[str]]]] = []
        for segment_count in self._segment_count_options():
            for family_lines, segment_families in self._family_pattern_options(segment_count):
                text = "\n<families>\n"
                text += "".join(f"{line}\n" for line in family_lines)
                text += "</families>\n<segments>\n"
                options.append((text, (segment_count, list(segment_families))))
        self._choose_with_values(options, self._after_family_block)

    def _choose_with_values(self, options: Sequence[Tuple[str, object]], callback) -> None:
        candidates = []
        for text, value in options:
            token_ids = self._encode(text)
            if token_ids:
                candidates.append({"ids": token_ids, "value": value})
        if not candidates:
            raise ValueError("Dynamic MusicLayout schema choice has no tokenizable options.")
        self._choice_candidates = candidates
        self._choice_progress = 0
        self._choice_callback = callback

    def _segment_count_options(self) -> List[int]:
        if self.duration < 20:
            return [2]
        max_by_min_span = max(1, self.duration // self.min_segment_seconds)
        max_count = min(8, max(2, max_by_min_span))
        if self.duration >= 120:
            min_count = 3
        elif self.duration >= 60:
            min_count = 2
        else:
            min_count = 2
        return list(range(min_count, max_count + 1))

    def _family_pattern_options(
        self, segment_count: int
    ) -> List[Tuple[List[str], List[str]]]:
        patterns: List[Tuple[List[str], List[str]]] = []
        same_families = [
            f"<fam> id=fam_0 members={','.join(f's{i}' for i in range(segment_count))} "
            f"count={segment_count} adj=false </fam>"
        ]
        patterns.append((same_families, ["fam_0"] * segment_count))

        unique_families = [
            f"<fam> id=fam_{i} members=s{i} count=1 adj=false </fam>"
            for i in range(segment_count)
        ]
        patterns.append((unique_families, [f"fam_{i}" for i in range(segment_count)]))

        if segment_count >= 3:
            arc_families = []
            segment_families = []
            family_members = {
                "fam_0": ["s0"],
                "fam_1": [f"s{i}" for i in range(1, segment_count - 1)],
                "fam_2": [f"s{segment_count - 1}"],
            }
            for family_id, members in family_members.items():
                arc_families.append(
                    f"<fam> id={family_id} members={','.join(members)} "
                    f"count={len(members)} adj=false </fam>"
                )
            for index in range(segment_count):
                if index == 0:
                    segment_families.append("fam_0")
                elif index == segment_count - 1:
                    segment_families.append("fam_2")
                else:
                    segment_families.append("fam_1")
            patterns.append((arc_families, segment_families))
        return patterns

    def _after_family_block(self, value: object) -> None:
        segment_count, segment_families = value  # type: ignore[misc]
        self.segment_count = int(segment_count)
        self.segment_families = list(segment_families)
        self.segment_index = 0
        self.current_start = 0
        self._phase = "segment_open"

    def _choose_time_end(self) -> None:
        remaining_segments = self.segment_count - self.segment_index - 1
        if remaining_segments <= 0:
            options = [(f"{self.duration} label=", self.duration)]
        else:
            min_end = self.current_start + self.min_segment_seconds
            max_end = self.duration - remaining_segments * self.min_segment_seconds
            if max_end < min_end:
                max_end = min_end
            options = [(f"{end} label=", end) for end in range(min_end, max_end + 1)]
        self._choose_with_values(options, self._after_time_end)

    def _after_time_end(self, value: object) -> None:
        self.current_end = int(value)
        self._phase = "label"

    def _after_label(self, _value: object) -> None:
        self._force(" texture=")
        self._phase = "texture"

    def _after_texture(self, _value: object) -> None:
        self._force(" change=")
        self._phase = "change"

    def _after_change(self, _value: object) -> None:
        family_id = self.segment_families[self.segment_index]
        self._force(f" fam={family_id} fam_role=")
        self._phase = "fam_role"

    def _after_fam_role(self, _value: object) -> None:
        self._force(" variation=")
        self._phase = "variation"

    def _after_variation(self, _value: object) -> None:
        self._force(" repeat=")
        self._phase = "repeat"

    def _after_repeat(self, _value: object) -> None:
        self._force("\n<roles> ")
        self.current_role_entries = 0
        self._phase = "role_instrument"

    def _after_role_instrument(self, _value: object) -> None:
        self._phase = "role_register"

    def _after_role_register(self, _value: object) -> None:
        self._phase = "role_density"

    def _after_role_density(self, _value: object) -> None:
        self._phase = "role_energy"

    def _after_role_energy(self, _value: object) -> None:
        self.current_role_entries += 1
        self._phase = "role_separator"

    def _choose_role_separator(self) -> None:
        options: List[Tuple[str, str]] = []
        if self.current_role_entries < self.max_role_entries:
            options.append((" | ", "more"))
        options.append((" </roles>\n</seg>\n", "end"))
        self._choose_with_values(options, self._after_role_separator)

    def _after_role_separator(self, value: object) -> None:
        if value == "more":
            self._phase = "role_instrument"
            return
        self.current_start = self.current_end
        self.segment_index += 1
        if self.segment_index >= self.segment_count:
            self._phase = "layout_close"
        else:
            self._phase = "segment_open"


def _collect_audio_code_token_ids(tokenizer) -> List[int]:
    """Collect tokenizer IDs corresponding to ACE-Step audio code tokens."""
    cached = getattr(tokenizer, "_musiclayout_audio_code_token_ids", None)
    if cached is not None:
        return cached

    audio_code_ids = sorted(
        token_id
        for token, token_id in tokenizer.get_vocab().items()
        if token.startswith(_AUDIO_CODE_PREFIX) and token.endswith(_AUDIO_CODE_SUFFIX)
    )
    setattr(tokenizer, "_musiclayout_audio_code_token_ids", audio_code_ids)
    return audio_code_ids


def _resolve_single_token_id(tokenizer, token_text: str) -> Optional[int]:
    """Resolve a literal token text to a single tokenizer id if possible."""
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else None
    if isinstance(vocab, dict) and token_text in vocab:
        token_id = int(vocab[token_text])
        return token_id if token_id >= 0 else None

    token_ids = tokenizer.encode(token_text, add_special_tokens=False)
    if len(token_ids) != 1:
        return None
    token_id = int(token_ids[0])
    if token_id < 0:
        return None

    if hasattr(tokenizer, "convert_ids_to_tokens"):
        if tokenizer.convert_ids_to_tokens(token_id) != token_text:
            return None
    elif hasattr(tokenizer, "decode"):
        decoded = tokenizer.decode([token_id], skip_special_tokens=False)
        if decoded != token_text:
            return None

    return token_id


def _has_explicit_layout_plan(plan_text: str) -> bool:
    """Return whether the text contains a well-formed <layout>...</layout> block."""
    start = plan_text.find("<layout>")
    end = plan_text.find("</layout>")
    if start == -1 or end == -1 or start >= end:
        return False
    body = plan_text[start + len("<layout>") : end].strip()
    return bool(body)


def _has_legal_plan_structure(generated_text: str) -> bool:
    """Return whether text follows <think>...</think><layout>...</layout>."""
    think_start = generated_text.find("<think>")
    think_end = generated_text.find("</think>")
    layout_start = generated_text.find("<layout>")
    layout_end = generated_text.find("</layout>")
    return (
        think_start != -1
        and think_end != -1
        and layout_start != -1
        and layout_end != -1
        and think_start <= think_end < layout_start < layout_end
    )


def _require_explicit_layout_plan(plan_text: str) -> str:
    """Validate that the pipeline has a textual MusicLayout plan before code decoding."""
    if not _has_explicit_layout_plan(plan_text):
        raise ValueError(
            "Expected an explicit textual MusicLayout plan enclosed in "
            "<layout>...</layout> before audio-code generation."
        )
    return plan_text


def _load_plan_bundle(plan_json_path: str) -> Dict[str, str]:
    """Load a saved plan bundle so users can edit/reuse textual plans between stages."""
    with open(plan_json_path) as f:
        payload = json.load(f)

    if not isinstance(payload, dict):
        raise ValueError(f"Plan bundle must be a JSON object: {plan_json_path}")

    plan_text = str(payload.get("plan_text", "")).strip()
    cot_text = str(payload.get("cot_text", "")).strip()
    _require_explicit_layout_plan(plan_text)
    return {"cot_text": cot_text, "plan_text": plan_text}


def _apply_top_p_filter(logits: torch.Tensor, top_p: Optional[float]) -> torch.Tensor:
    """Apply nucleus filtering to logits."""
    if top_p is None or not (0.0 < top_p < 1.0):
        return logits

    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    sorted_indices_to_remove = cumulative_probs > top_p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = False

    filtered = logits.clone()
    indices_to_remove = sorted_indices[sorted_indices_to_remove]
    filtered[indices_to_remove] = float("-inf")
    return filtered


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_p: Optional[float],
) -> int:
    """Sample a token id from logits with temperature + top-p."""
    if temperature <= 0:
        return int(torch.argmax(logits).item())

    adjusted = logits / temperature
    adjusted = _apply_top_p_filter(adjusted, top_p)
    if not torch.isfinite(adjusted).any():
        adjusted = logits.clone()
        adjusted[~torch.isfinite(adjusted)] = float("-inf")
        if not torch.isfinite(adjusted).any():
            adjusted = torch.zeros_like(logits)
    probs = torch.softmax(adjusted, dim=-1)
    if not torch.isfinite(probs).all() or torch.sum(probs) <= 0:
        return int(torch.argmax(logits).item())
    token = torch.multinomial(probs, num_samples=1)
    return int(token.item())


def _build_plan_blocked_token_ids(tokenizer) -> List[int]:
    """Build token IDs blocked during plan decoding."""
    blocked = set(_collect_audio_code_token_ids(tokenizer))

    for attr in ("all_special_ids", "additional_special_tokens_ids"):
        token_ids = getattr(tokenizer, attr, None)
        if token_ids:
            blocked.update(int(token_id) for token_id in token_ids if token_id is not None)

    if tokenizer.eos_token_id is not None:
        blocked.add(int(tokenizer.eos_token_id))
    if tokenizer.pad_token_id is not None:
        blocked.add(int(tokenizer.pad_token_id))

    im_end_token_id = _resolve_single_token_id(tokenizer, "<|im_end|>")
    if im_end_token_id is not None:
        blocked.add(im_end_token_id)
    return sorted(blocked)


def _extract_cot_duration_seconds(cot_text: str) -> Optional[float]:
    """Extract duration seconds from a generated <think> block."""
    match = re.search(
        r"^\s*duration\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$",
        cot_text or "",
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if not match:
        return None
    try:
        duration = float(match.group(1))
    except (TypeError, ValueError):
        return None
    return duration if duration > 0 else None


def _target_audio_code_count(duration_sec: float) -> int:
    """ACE-Step length control: 5 audio-code tokens per second, then forced EOS."""
    if duration_sec <= 0:
        raise ValueError("duration_sec must be positive for audio-code generation.")
    return max(1, int(float(duration_sec) * 5))


def _resolve_audio_duration_seconds(
    *,
    duration_source: str,
    requested_duration_sec: Optional[float],
    cot_text: str,
    plan_text: str,
) -> float:
    """Resolve the code/render duration using the selected paper protocol."""
    if duration_source == "explicit":
        if requested_duration_sec is None:
            raise ValueError("--duration is required when --duration-source=explicit.")
        if requested_duration_sec <= 0:
            raise ValueError("duration_sec must be positive when provided.")
        return float(requested_duration_sec)

    if duration_source == "cot":
        cot_duration = _extract_cot_duration_seconds(cot_text)
        if cot_duration is None:
            raise ValueError("Generated CoT does not contain a positive duration value.")
        return cot_duration

    if duration_source == "layout":
        parsed = parse_layout_text(plan_text)
        segments = parsed.get("segments", [])
        if not segments:
            raise ValueError("Validated MusicLayout contains no segments.")
        layout_duration = float(segments[-1]["end_sec"])
        if layout_duration <= 0:
            raise ValueError(f"Invalid layout-derived duration: {layout_duration}")
        return layout_duration

    raise ValueError(f"Unknown duration source: {duration_source!r}")


def _label_choices_for_position(index: int, segment_count: int) -> List[str]:
    if index == 0:
        return ["intro", "build", "transition"]
    if index == segment_count - 1:
        return ["outro", "chorus", "hook"]
    if index == 1:
        return ["verse", "build", "solo", "transition"]
    if index == segment_count - 2:
        return ["bridge", "breakdown", "chorus", "solo"]
    return ["chorus", "bridge", "solo", "transition", "build", "breakdown"]


def _layout_label_choices_for_position(index: int, segment_count: int) -> List[str]:
    if index == 0:
        return ["intro"]
    if index == segment_count - 1:
        return ["outro"]
    return [
        label
        for label in _label_choices_for_position(index, segment_count)
        if label not in {"intro", "outro"}
    ]


def _texture_choices_for_position(index: int, segment_count: int) -> List[str]:
    if index == 0:
        return ["melodic_front", "harmonic_bed", "sparse_pulse", "layered"]
    if index == segment_count - 1:
        return ["harmonic_bed", "melodic_front", "layered"]
    if index >= max(1, segment_count - 2):
        return ["build_up", "rhythm_driven", "layered", "contrast"]
    return ["layered", "melodic_front", "rhythm_driven", "contrast", "build_up"]


def _change_choices_for_position(index: int, segment_count: int) -> List[str]:
    if index == 0:
        return ["entry"]
    if index == segment_count - 1:
        return ["outro", "drop", "contrast"]
    if index >= max(1, segment_count - 2):
        return ["lift", "drop", "contrast", "continuation"]
    return ["continuation", "lift", "contrast", "drop"]


def _layout_change_choices_for_position(index: int, segment_count: int) -> List[str]:
    if index == segment_count - 1:
        return ["outro"]
    return _change_choices_for_position(index, segment_count)


def _fam_role_choices_for_position(index: int, segment_count: int) -> List[str]:
    if index == 0:
        return ["intro_anchor"]
    if index == segment_count - 1:
        return ["outro_anchor", "secondary_repeat"]
    if index == 1:
        return ["primary_repeat", "unique", "adjacent_variant"]
    return ["unique", "adjacent_variant", "secondary_repeat", "primary_repeat"]


def _variation_choices_for_position(index: int, segment_count: int) -> List[str]:
    if segment_count <= 1:
        return ["unique"]
    if index == 0:
        return ["same", "light_var"]
    if index >= max(1, segment_count - 2):
        return ["light_var", "strong_var", "same"]
    return ["same", "light_var", "strong_var"]


def _adaptive_musiclayout_schema_program_dynamic(
    *,
    duration_sec: Optional[float] = None,
) -> List[Tuple[str, object]]:
    return [("dynamic", _DynamicLayoutSchemaController(duration_sec=duration_sec))]


def _has_musiclayout_plan(plan_text: str) -> bool:
    return validate_layout_text(plan_text).ok


def _generate_plan_tokens(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    tokenizer,
    max_new_tokens: int,
    temperature: float,
    top_p: Optional[float],
    max_think_tokens: int = 256,
    min_layout_body_tokens: int = 1,
    layout_close_margin_tokens: int = 0,
    cot_schema_text: Optional[str] = None,
    cot_schema_program: Optional[Sequence[Tuple[str, object]]] = None,
    layout_schema_text: Optional[str] = None,
    layout_schema_program: Optional[Sequence[Tuple[str, Sequence[str] | str]]] = None,
) -> List[int]:
    """Generate plan tokens with explicit FSM-constrained phase control."""
    generated_ids = input_ids.clone()
    attn_mask = attention_mask.clone()
    past_key_values = None
    new_tokens: List[int] = []
    constrained_processor = _PlanConstrainedLogitsProcessor(
        tokenizer,
        max_new_tokens=max_new_tokens,
        max_think_tokens=max_think_tokens,
        min_layout_body_tokens=min_layout_body_tokens,
        layout_close_margin_tokens=layout_close_margin_tokens,
        cot_schema_text=cot_schema_text,
        cot_schema_program=cot_schema_program,
        layout_schema_text=layout_schema_text,
        layout_schema_program=layout_schema_program,
    )

    with torch.no_grad():
        for _ in range(max_new_tokens):
            model_input_ids = (
                generated_ids if past_key_values is None else generated_ids[:, -1:]
            )
            outputs = model(
                input_ids=model_input_ids,
                attention_mask=attn_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )

            next_logits = outputs.logits[:, -1, :]
            next_logits = constrained_processor(generated_ids, next_logits)
            next_token_id = _sample_next_token(
                next_logits[0], temperature=temperature, top_p=top_p
            )

            constrained_processor.update_state(next_token_id)
            new_tokens.append(next_token_id)

            next_token = torch.tensor(
                [[next_token_id]],
                device=generated_ids.device,
                dtype=generated_ids.dtype,
            )
            generated_ids = torch.cat([generated_ids, next_token], dim=1)
            next_mask = torch.ones(
                (attn_mask.shape[0], 1), device=attn_mask.device, dtype=attn_mask.dtype
            )
            attn_mask = torch.cat([attn_mask, next_mask], dim=1)
            past_key_values = getattr(outputs, "past_key_values", None)

            if constrained_processor.done:
                return new_tokens

    raise ValueError(
        "Plan decoding failed fast: did not finish legal "
        "<think>...</think><layout>...</layout> within max_new_tokens."
    )


def _load_constrained_processor_class(acestep_root: str):
    """Import ACE-Step constrained logits processor without editing upstream."""
    acestep_root_str = str(Path(acestep_root).resolve())
    if acestep_root_str not in sys.path:
        sys.path.insert(0, acestep_root_str)

    from acestep.constrained_logits_processor import MetadataConstrainedLogitsProcessor

    return MetadataConstrainedLogitsProcessor


def _build_codes_constrained_processor(
    tokenizer, target_duration: float, acestep_root: str
):
    """Build and configure constrained processor for audio-code-only decoding."""
    processor_cls = _load_constrained_processor_class(acestep_root)
    processor = processor_cls(
        tokenizer=tokenizer, enabled=True, debug=False, skip_genres=True
    )
    processor.reset()
    processor.enabled = True
    processor.set_generation_phase("codes")
    processor.set_target_duration(target_duration)
    processor.set_stop_at_reasoning(False)
    return processor


def _generate_constrained_tokens(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    constrained_processor,
    max_new_tokens: int,
    temperature: float,
    top_p: Optional[float],
    eos_token_id: Optional[int],
    pad_token_id: Optional[int],
    target_audio_codes: Optional[int] = None,
) -> List[int]:
    """Autoregressive generation loop that updates constrained FSM state each token."""
    generated_ids = input_ids.clone()
    attn_mask = attention_mask.clone()
    past_key_values = None
    new_tokens: List[int] = []
    audio_code_count = 0

    with torch.no_grad():
        for _ in range(max_new_tokens):
            model_input_ids = (
                generated_ids if past_key_values is None else generated_ids[:, -1:]
            )
            outputs = model(
                input_ids=model_input_ids,
                attention_mask=attn_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )

            next_logits = outputs.logits[:, -1, :]
            next_logits = constrained_processor(generated_ids, next_logits)
            if target_audio_codes is not None and audio_code_count < target_audio_codes:
                blocked_stop_ids = [
                    token_id
                    for token_id in (eos_token_id, pad_token_id)
                    if token_id is not None
                ]
                if blocked_stop_ids:
                    next_logits[:, sorted(set(blocked_stop_ids))] = float("-inf")
            next_token_id = _sample_next_token(
                next_logits[0], temperature=temperature, top_p=top_p
            )

            constrained_processor.update_state(next_token_id)
            new_tokens.append(next_token_id)
            code_tokenizer = getattr(constrained_processor, "tokenizer", None)
            if (
                target_audio_codes is not None
                and code_tokenizer is not None
                and _decode_audio_code_token(code_tokenizer, next_token_id) is not None
            ):
                audio_code_count += 1

            next_token = torch.tensor(
                [[next_token_id]],
                device=generated_ids.device,
                dtype=generated_ids.dtype,
            )
            generated_ids = torch.cat([generated_ids, next_token], dim=1)
            next_mask = torch.ones(
                (attn_mask.shape[0], 1), device=attn_mask.device, dtype=attn_mask.dtype
            )
            attn_mask = torch.cat([attn_mask, next_mask], dim=1)
            past_key_values = getattr(outputs, "past_key_values", None)

            if target_audio_codes is not None and audio_code_count >= target_audio_codes:
                break
            if eos_token_id is not None and next_token_id == eos_token_id:
                break
            if pad_token_id is not None and next_token_id == pad_token_id:
                break

    return new_tokens


def _decode_audio_code_token(tokenizer, token_id: int) -> Optional[int]:
    """Decode a single token id as an ACE-Step audio code token."""
    text = tokenizer.decode([token_id], skip_special_tokens=False)
    if not text.startswith(_AUDIO_CODE_PREFIX) or not text.endswith(_AUDIO_CODE_SUFFIX):
        return None

    value_str = text[len(_AUDIO_CODE_PREFIX) : -len(_AUDIO_CODE_SUFFIX)]
    if not value_str.isdigit():
        return None

    value = int(value_str)
    if 0 <= value <= _MAX_AUDIO_CODE:
        return value
    return None


def _extract_audio_codes_from_token_ids(
    tokenizer, token_ids: Sequence[int]
) -> List[int]:
    """Extract audio code integers from generated token ids."""
    codes: List[int] = []
    for token_id in token_ids:
        code = _decode_audio_code_token(tokenizer, token_id)
        if code is not None:
            codes.append(code)
    return codes


def generate_plan(
    model: MusicLayoutLM,
    caption: str,
    lyrics: str = "",
    max_new_tokens: int = 800,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    max_think_tokens: int = 256,
    min_layout_body_tokens: int = 1,
    layout_close_margin_tokens: int = 0,
    *,
    max_attempts: Optional[int] = None,
    duration_sec: Optional[float] = None,
    enforce_schema_layout: Optional[bool] = None,
    diagnostics_dir: Optional[Path] = None,
    diagnostic_seed: Optional[int] = None,
) -> Tuple[str, str]:
    """Generate CoT metadata + MusicLayout plan.

    ``max_attempts`` overrides the protocol default for retry-oriented runs.

    Returns:
        (cot_text, plan_text) — the standalone CoT block and the <layout>...</layout> block.
    """
    tokenizer = model.tokenizer

    # Build prompt
    messages = [
        {
            "role": "system",
            "content": (
                f"# Instruction\n"
                f"{get_system_instruction('plan')}\n\n"
            ),
        },
        {"role": "user", "content": f"# Caption\n{caption}\n\n# Lyric\n{lyrics}\n"},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.model.device)
    model_inputs = {
        key: value
        for key, value in inputs.items()
        if key in {"input_ids", "attention_mask"}
    }

    layout_schema_program = None
    resolved_max_attempts = 1
    if temperature is None:
        temperature = 0.7
    if enforce_schema_layout is None:
        enforce_schema_layout = False
    if not enforce_schema_layout:
        # MusicLayout's default inference path keeps layout content free, but the audio
        # stage still requires a parseable MusicLayout. Retry stochastic plan
        # samples before surfacing a validation error.
        resolved_max_attempts = 3 if temperature > 0 else 1
    if enforce_schema_layout:
        layout_schema_program = _adaptive_musiclayout_schema_program_dynamic(
            duration_sec=duration_sec
        )
        resolved_max_attempts = 1

    if max_attempts is not None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")
        resolved_max_attempts = int(max_attempts)

    last_error: Optional[Exception] = None
    for attempt in range(resolved_max_attempts):
        generated_ids = _generate_plan_tokens(
            model=model.model,
            input_ids=model_inputs["input_ids"],
            attention_mask=model_inputs["attention_mask"],
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            max_think_tokens=max_think_tokens,
            min_layout_body_tokens=min_layout_body_tokens,
            layout_close_margin_tokens=layout_close_margin_tokens,
            cot_schema_text=None,
            cot_schema_program=None,
            layout_schema_program=layout_schema_program,
        )
        generated_text = _trim_after_tag(
            tokenizer.decode(generated_ids, skip_special_tokens=False), "</layout>"
        )

        plan_text_for_diagnostics = ""
        cot_text_for_diagnostics = ""
        legal_structure = _has_legal_plan_structure(generated_text)
        schema_errors: list[str] = []
        try:
            if not legal_structure:
                raise ValueError(
                    "Plan decoding failed fast: illegal structure. Expected "
                    "<think>...</think><layout>...</layout>."
                )
            cot_text, plan_text = _split_cot_and_plan(generated_text)
            cot_text_for_diagnostics = cot_text
            plan_text_for_diagnostics = plan_text
            _require_explicit_layout_plan(plan_text)
            schema_errors = list(validate_layout_text(plan_text).errors)
            if schema_errors:
                raise ValueError(
                    "Plan decoding failed fast: generated layout did not satisfy "
                    "the MusicLayout schema."
                )
            return cot_text, plan_text
        except ValueError as exc:
            last_error = exc
            if diagnostics_dir is not None:
                diagnostics_dir.mkdir(parents=True, exist_ok=True)
                diagnostic = {
                    "attempt": attempt + 1,
                    "seed": diagnostic_seed,
                    "schema": "musiclayout",
                    "legal_structure": legal_structure,
                    "schema_errors": schema_errors,
                    "error": repr(exc),
                    "generated_text": generated_text,
                    "cot_text": cot_text_for_diagnostics,
                    "layout_text": plan_text_for_diagnostics,
                }
                (diagnostics_dir / f"attempt_{attempt + 1:03d}.json").write_text(
                    json.dumps(diagnostic, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            if attempt + 1 >= resolved_max_attempts:
                break

    raise last_error or ValueError("Plan decoding failed fast.")


_INSTRUCTION_MAP: dict[str, str] = {
    "semantic": CODES_INSTRUCTION,
    "layout2audio": LAYOUT2AUDIO_INSTRUCTION,
    "uni": FULL_SEQUENCE_INSTRUCTION,
}


def generate_codes(
    model: MusicLayoutLM,
    caption: str,
    lyrics: str,
    cot_text: str,
    plan_text: str,
    duration_sec: float,
    temperature: float = 0.85,
    top_p: float = 0.95,
    task_type: str = "semantic",
    acestep_root: str = "third_party/ACE-Step-1.5",
) -> List[int]:
    """Generate audio codes conditioned on plan.

    The CoT + plan are included as the assistant's prefix, and the model
    continues generating audio code tokens.

    Args:
        task_type: "semantic" (default), "layout2audio", or "uni". Controls
            which system instruction is shown to the model. Must match the task
            used during training to avoid distribution shift.
    Returns:
        List of integer audio codes (0-63999).
    """
    tokenizer = model.tokenizer
    normalized_task_type = task_type if task_type in _INSTRUCTION_MAP else "semantic"

    _require_explicit_layout_plan(plan_text)

    # Render the exact training sequence with one sentinel audio token, then
    # stop immediately before it. This preserves every chat/whitespace detail
    # while leaving the assistant response open for autoregressive audio codes.
    sentinel = "<|audio_code_0|>"
    messages = build_chat_messages(
        caption=caption,
        lyrics=lyrics,
        cot_text=cot_text,
        plan_text=plan_text,
        audio_codes_str=sentinel,
        task_type=normalized_task_type,
    )
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    sentinel_index = full_text.rfind(sentinel)
    if sentinel_index < 0:
        raise ValueError("Audio sentinel missing from formatted generation prefix.")
    full_text = full_text[:sentinel_index]
    inputs = tokenizer(full_text, return_tensors="pt").to(model.model.device)

    # Target number of codes at 5Hz; constrained decoder enforces this and then EOS.
    target_codes = _target_audio_code_count(duration_sec)
    # Some checkpoints occasionally emit non-audio control/text tokens during
    # code decoding. Keep a larger budget so long-form requests can still reach
    # the requested number of valid audio-code tokens.
    max_new_tokens = max(target_codes + 16, target_codes * 4)

    constrained_processor = _build_codes_constrained_processor(
        tokenizer,
        target_duration=duration_sec,
        acestep_root=acestep_root,
    )
    generated_token_ids = _generate_constrained_tokens(
        model=model.model,
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        constrained_processor=constrained_processor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        target_audio_codes=target_codes,
    )
    codes = _extract_audio_codes_from_token_ids(tokenizer, generated_token_ids)
    if len(codes) > target_codes:
        codes = codes[:target_codes]

    logger.info(f"Generated {len(codes)} audio codes (target: {target_codes})")

    return codes


def generate_full(
    model: MusicLayoutLM,
    caption: str,
    lyrics: str = "",
    duration_sec: Optional[float] = None,
    duration_source: str = "layout",
    plan_max_new_tokens: int = 800,
    plan_max_attempts: Optional[int] = None,
    plan_temperature: Optional[float] = None,
    plan_top_p: Optional[float] = None,
    codes_temperature: float = 0.85,
    codes_top_p: float = 0.95,
    plan_bundle: Optional[Dict[str, str]] = None,
    task_type: str = "semantic",
    enforce_schema_layout: Optional[bool] = None,
    acestep_root: str = "third_party/ACE-Step-1.5",
) -> Dict:
    """Full pipeline: generate plan, then audio codes.

    Args:
        task_type: "semantic" (default), "layout2audio", or "uni". Controls the
            system instruction used for audio code generation. Must match
            the task used during training.

    Returns:
        Dict with keys: cot_text, plan_text, audio_codes, audio_codes_str, metadata.
    """
    if plan_bundle is None:
        logger.info(f"Generating plan for: {caption[:80]}...")
        cot_text, plan_text = generate_plan(
            model,
            caption,
            lyrics,
            max_new_tokens=plan_max_new_tokens,
            max_attempts=plan_max_attempts,
            duration_sec=duration_sec,
            temperature=plan_temperature,
            top_p=plan_top_p,
            enforce_schema_layout=enforce_schema_layout,
        )
        logger.info(f"Plan generated ({len(plan_text)} chars)")
    else:
        cot_text = plan_bundle.get("cot_text", "")
        plan_text = plan_bundle["plan_text"]
        logger.info("Using precomputed textual MusicLayout plan")

    _require_explicit_layout_plan(plan_text)
    result = validate_layout_text(plan_text)
    if not result.ok:
        raise ValueError(f"Invalid MusicLayout plan: {result.errors}")

    audio_duration_sec = _resolve_audio_duration_seconds(
        duration_source=duration_source,
        requested_duration_sec=duration_sec,
        cot_text=cot_text,
        plan_text=plan_text,
    )
    target_codes = _target_audio_code_count(audio_duration_sec)
    logger.info(
        f"Generating audio codes (target: {audio_duration_sec}s = {target_codes} codes)..."
    )
    codes = generate_codes(
        model,
        caption,
        lyrics,
        cot_text,
        plan_text,
        duration_sec=audio_duration_sec,
        temperature=codes_temperature,
        top_p=codes_top_p,
        task_type=task_type,
        acestep_root=acestep_root,
    )

    # Format codes as ACE-Step expects
    codes_str = "".join(f"<|audio_code_{c}|>" for c in codes)

    return {
        "cot_text": cot_text,
        "plan_text": plan_text,
        "audio_codes": codes,
        "audio_codes_str": codes_str,
        "num_codes": len(codes),
        "target_duration_sec": audio_duration_sec,
        "duration_source": duration_source,
        "schema_version": "musiclayout",
    }


def render_with_dit(
    audio_codes_str: str,
    caption: str,
    lyrics: str,
    duration_sec: float,
    acestep_root: str,
    config_path: str = "acestep-v15-turbo",
    device: str = "cpu",
    output_path: str = "output_musiclayout.wav",
    seed: int = 8602,
) -> str:
    """Feed generated audio codes to ACE-Step's DiT for WAV rendering.

    Returns:
        Path to the generated WAV file.
    """
    requested_output = Path(output_path).expanduser().resolve()
    if requested_output.suffix.lower() != ".wav":
        raise ValueError("DiT --output must end in .wav")
    requested_output.parent.mkdir(parents=True, exist_ok=True)

    acestep_root = str(Path(acestep_root).resolve())
    if acestep_root not in sys.path:
        sys.path.insert(0, acestep_root)

    from acestep.handler import AceStepHandler
    from acestep.inference import generate_music, GenerationParams, GenerationConfig

    # Initialize ACE-Step
    handler = AceStepHandler()
    status, success = handler.initialize_service(
        project_root=acestep_root,
        config_path=config_path,
        device=device,
    )
    if not success:
        raise RuntimeError(f"Failed to init ACE-Step: {status}")

    # Generate using pre-computed audio codes
    params = GenerationParams(
        task_type="text2music",
        caption=caption,
        lyrics=lyrics or "[Instrumental]",
        duration=duration_sec,
        audio_codes=audio_codes_str,
        thinking=False,  # We already have codes, skip LM
        inference_steps=8,
    )
    config = GenerationConfig(
        batch_size=1,
        use_random_seed=False,
        seeds=[int(seed)],
        audio_format="wav",
    )

    # Use the LLM handler stub (not needed since thinking=False)
    from acestep.llm_inference import LLMHandler

    llm_handler = LLMHandler()

    result = generate_music(
        handler,
        llm_handler,
        params,
        config,
        save_dir=str(requested_output.parent),
    )

    if result.audios:
        audio_result = result.audios[0]
        if isinstance(audio_result, dict) and "path" in audio_result:
            generated_path = Path(str(audio_result["path"])).resolve()
        else:
            generated_path = Path(str(audio_result)).resolve()
        if not generated_path.is_file():
            raise RuntimeError(f"ACE-Step reported a missing output: {generated_path}")
        if generated_path != requested_output:
            generated_path.replace(requested_output)
        logger.info("WAV rendered: %s", requested_output)
        return str(requested_output)

    raise RuntimeError(f"DiT rendering failed: {result.status_message}")


def _split_cot_and_plan(text: str) -> Tuple[str, str]:
    """Split generated text into CoT and plan portions."""
    think_end = text.find("</think>")
    if think_end == -1:
        # No CoT found, treat everything as plan
        return "", text.strip()

    cot_text = text[: think_end + len("</think>")].strip()
    remainder = text[think_end + len("</think>") :].strip()

    # Extract layout block from remainder
    layout_start = remainder.find("<layout>")
    layout_end = remainder.find("</layout>")
    if layout_start != -1 and layout_end != -1:
        plan_text = remainder[layout_start : layout_end + len("</layout>")].strip()
    else:
        plan_text = remainder

    return cot_text, plan_text


def _load_inference_config(path: Optional[str]) -> dict:
    """Load the paper inference YAML and flatten its CLI-relevant settings."""
    if not path:
        return {}
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    model = config.get("model", {})
    generation = config.get("generation", {})
    plan = generation.get("plan", {})
    audio_codes = generation.get("audio_codes", {})
    randomness = config.get("randomness", {})
    checkpoint = os.path.expandvars(str(model.get("checkpoint") or "")) or None
    return {
        "model_path": checkpoint,
        "acestep_config": model.get("renderer_config", "acestep-v15-turbo"),
        "duration_source": generation.get("duration_source", "layout"),
        "plan_temperature": plan.get("temperature", 0.8),
        "plan_top_p": plan.get("top_p", 0.95),
        "plan_max_new_tokens": plan.get("max_new_tokens", 3200),
        "plan_max_attempts": plan.get("max_attempts_per_seed", 3),
        "enforce_schema_layout": not bool(
            plan.get("constrain_outer_boundaries_only", True)
        ),
        "codes_temperature": audio_codes.get("temperature", 0.9),
        "codes_top_p": audio_codes.get("top_p", 0.95),
        "seed": randomness.get("base_seed", 8602),
    }


def main():
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument(
        "--config", default=None, help="Optional inference YAML configuration"
    )
    config_args, _ = config_parser.parse_known_args()
    config_defaults = _load_inference_config(config_args.config)

    parser = argparse.ArgumentParser(
        description="MusicLayoutLM Inference", parents=[config_parser]
    )
    parser.add_argument(
        "--model-path",
        default=config_defaults.get("model_path"),
        help="Path to trained model (or set it in --config)",
    )
    parser.add_argument("--caption", required=True, help="Text caption/description")
    parser.add_argument("--lyrics", default="", help="Lyrics (empty for instrumental)")
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help=(
            "Optional duration hint for plan generation, and the strict code/render "
            "duration when --duration-source=explicit. It never rewrites generated "
            "CoT or layout text."
        ),
    )
    parser.add_argument(
        "--duration-source",
        choices=["layout", "cot", "explicit"],
        default=config_defaults.get("duration_source", "layout"),
        help=(
            "Source of the strict 5 Hz audio-code and renderer duration. The paper "
            "protocol and default use the validated MusicLayout's final segment end."
        ),
    )
    parser.add_argument(
        "--plan-temperature",
        type=float,
        default=config_defaults.get("plan_temperature", 0.7),
        help="Sampling temperature for MusicLayout generation.",
    )
    parser.add_argument(
        "--plan-max-new-tokens",
        type=int,
        default=config_defaults.get("plan_max_new_tokens", 800),
        help="Maximum new tokens for plan generation.",
    )
    parser.add_argument(
        "--plan-top-p",
        type=float,
        default=config_defaults.get("plan_top_p"),
        help="Optional nucleus top-p for plan generation when temperature > 0.",
    )
    parser.add_argument(
        "--plan-max-attempts",
        type=int,
        default=config_defaults.get("plan_max_attempts", 3),
        help="Maximum attempts to obtain a valid MusicLayout plan.",
    )
    parser.add_argument(
        "--codes-temperature",
        type=float,
        default=config_defaults.get("codes_temperature", 0.85),
        help="Sampling temperature for audio-code generation.",
    )
    parser.add_argument(
        "--codes-top-p",
        type=float,
        default=config_defaults.get("codes_top_p", 0.95),
        help="Nucleus top-p for audio-code generation.",
    )
    parser.add_argument(
        "--mode",
        choices=["plan", "codes", "full"],
        default="codes",
        help="Generation mode",
    )
    parser.add_argument(
        "--acestep-root",
        default="third_party/ACE-Step-1.5",
        help="ACE-Step project root",
    )
    parser.add_argument(
        "--acestep-config",
        default=config_defaults.get("acestep_config", "acestep-v15-turbo"),
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--seed",
        type=int,
        default=config_defaults.get("seed", 8602),
        help="RNG seed for plan decoding, audio-code decoding, and optional DiT rendering",
    )
    parser.add_argument("--output", default="output_musiclayout.wav")
    parser.add_argument(
        "--output-json", default=None, help="Save generation result as JSON"
    )
    parser.add_argument(
        "--plan-input-json",
        default=None,
        help=(
            "Path to a JSON file containing cot_text and plan_text from a prior "
            "plan pass. Lets you inspect/edit the textual plan before code generation."
        ),
    )
    parser.add_argument(
        "--codes-task-type",
        choices=["semantic", "layout2audio"],
        default="semantic",
        help="System instruction for audio code generation (should match training task)",
    )
    parser.add_argument(
        "--enforce-schema-layout",
        action="store_true",
        help=(
            "Constrain generation with the MusicLayout field-level decoder. "
            "By default only the outer tags are constrained."
        ),
    )
    parser.add_argument(
        "--free-layout",
        action="store_true",
        help=(
            "Disable schema constraints inside <layout>; only force the outer "
            "<think>...</think><layout>...</layout> boundary. This is the default "
            "paper protocol."
        ),
    )
    args = parser.parse_args()
    if not args.model_path or "$" in args.model_path:
        parser.error(
            "provide --model-path or set MUSICLAYOUT_CHECKPOINT for the configured checkpoint"
        )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    _seed_everything(args.seed)
    logger.info("Using inference RNG seed: %d", args.seed)

    # Load model
    logger.info(f"Loading model from {args.model_path}...")
    model = MusicLayoutLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float32,
        device_map=args.device if args.device != "cpu" else None,
    )
    if args.device == "cpu" or args.device == "mps":
        model.model.to(args.device)
    model.model.eval()

    plan_bundle = (
        _load_plan_bundle(args.plan_input_json) if args.plan_input_json else None
    )
    if args.free_layout and args.enforce_schema_layout:
        parser.error("--free-layout and --enforce-schema-layout cannot be used together")
    if args.free_layout:
        enforce_schema_layout: Optional[bool] = False
    elif args.enforce_schema_layout:
        enforce_schema_layout = True
    else:
        enforce_schema_layout = bool(
            config_defaults.get("enforce_schema_layout", False)
        )
    if args.mode == "plan":
        if plan_bundle is not None:
            parser.error("--plan-input-json is only valid with 'codes' or 'full' mode")
        cot_text, plan_text = generate_plan(
            model,
            args.caption,
            args.lyrics,
            max_new_tokens=args.plan_max_new_tokens,
            max_attempts=args.plan_max_attempts,
            duration_sec=args.duration,
            temperature=args.plan_temperature,
            top_p=args.plan_top_p,
            enforce_schema_layout=enforce_schema_layout,
        )
        print("\n=== CoT Metadata ===")
        print(cot_text)
        print("\n=== MusicLayout Plan ===")
        print(plan_text)

        if args.output_json:
            with open(args.output_json, "w") as f:
                json.dump(
                    {"cot_text": cot_text, "plan_text": plan_text, "seed": args.seed},
                    f,
                    indent=2,
                )

    elif args.mode == "codes":
        result = generate_full(
            model,
            args.caption,
            args.lyrics,
            args.duration,
            duration_source=args.duration_source,
            plan_bundle=plan_bundle,
            task_type=args.codes_task_type,
            enforce_schema_layout=enforce_schema_layout,
            plan_max_new_tokens=args.plan_max_new_tokens,
            plan_max_attempts=args.plan_max_attempts,
            plan_temperature=args.plan_temperature,
            plan_top_p=args.plan_top_p,
            codes_temperature=args.codes_temperature,
            codes_top_p=args.codes_top_p,
            acestep_root=args.acestep_root,
        )
        print("\n=== CoT Metadata ===")
        print(result["cot_text"])
        print("\n=== MusicLayout Plan ===")
        print(result["plan_text"])
        print(f"\n=== Audio Codes ({result['num_codes']} codes) ===")
        print(
            result["audio_codes_str"][:200] + "..."
            if len(result["audio_codes_str"]) > 200
            else result["audio_codes_str"]
        )

        if args.output_json:
            result["seed"] = args.seed
            with open(args.output_json, "w") as f:
                json.dump(result, f, indent=2)

    elif args.mode == "full":
        result = generate_full(
            model,
            args.caption,
            args.lyrics,
            args.duration,
            duration_source=args.duration_source,
            plan_bundle=plan_bundle,
            task_type=args.codes_task_type,
            enforce_schema_layout=enforce_schema_layout,
            plan_max_new_tokens=args.plan_max_new_tokens,
            plan_max_attempts=args.plan_max_attempts,
            plan_temperature=args.plan_temperature,
            plan_top_p=args.plan_top_p,
            codes_temperature=args.codes_temperature,
            codes_top_p=args.codes_top_p,
            acestep_root=args.acestep_root,
        )

        wav_path = render_with_dit(
            audio_codes_str=result["audio_codes_str"],
            caption=args.caption,
            lyrics=args.lyrics,
            duration_sec=float(result["target_duration_sec"]),
            acestep_root=args.acestep_root,
            config_path=args.acestep_config,
            device=args.device,
            output_path=args.output,
            seed=args.seed,
        )

        result["wav_path"] = wav_path
        result["seed"] = args.seed
        print(f"\nGenerated WAV: {wav_path}")

        if args.output_json:
            with open(args.output_json, "w") as f:
                json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
