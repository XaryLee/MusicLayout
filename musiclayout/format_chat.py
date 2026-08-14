"""
Build tokenized chat-template sequences with task-specific label masking.

For ACE-Step's Qwen3 LM, the training sequence uses the chat template:
  System: instruction
  User: caption + lyrics
  Assistant: <think>CoT metadata</think>\n<layout>...</layout>\naudio_codes

Four task types control which tokens receive loss:
  - "plan":         loss on <layout>...</layout> only by default
  - "layout2audio": loss on audio code tokens only, conditioned on gold layout
  - "semantic":     loss on audio code tokens only
  - "prompt2audio": loss on audio code tokens only, conditioned on CoT but no layout
  - "uni":          loss on <layout>...</layout> + audio code tokens by default

The IGNORE_ID (-100) is used for masked positions in labels, matching
HuggingFace's CrossEntropyLoss convention.

Paper correspondence — ``Layout-Guided Autoregressive Generation`` and
``Training Strategy`` (§Methodology): this implements one sequence ``c,l,a``.
It places the MusicLayout plan before ACE-Step codes and makes the loss masks
for plan-only and layout-to-audio objectives. Audio starts immediately after
``</layout>`` so every code can attend to the explicit plan.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch

IGNORE_ID = -100

# Task-specific system instructions for the two-step MusicLayout process.
PLAN_INSTRUCTION = (
    "Write ACE-Step-style CoT metadata inside <think>...</think>. After the closing "
    "</think> tag, emit a multi-line MusicLayout plan enclosed in <layout>...</layout>. "
    "Do not emit audio semantic tokens."
)
CODES_INSTRUCTION = (
    "Given the caption, lyrics, and assistant-provided MusicLayout plan, continue "
    "by generating only audio semantic tokens. Do not rewrite the plan."
)
PROMPT2AUDIO_INSTRUCTION = (
    "Write ACE-Step-style CoT metadata inside <think>...</think>, then generate "
    "audio semantic tokens directly from the caption and lyrics. Do not emit a "
    "MusicLayout plan."
)
LAYOUT2AUDIO_INSTRUCTION = (
    "Generate audio semantic tokens conditioned on the provided MusicLayout. Use the "
    "caption, lyrics, and gold <layout>...</layout> as context. Do not rewrite the "
    "MusicLayout plan."
)
FULL_SEQUENCE_INSTRUCTION = (
    "Write ACE-Step-style CoT metadata inside <think>...</think>, then emit a multi-line "
    "MusicLayout plan enclosed in <layout>...</layout>, then emit audio semantic tokens."
)
MUSICLAYOUT_FIELD_GUIDE = (
    " MusicLayout field meanings: fam groups structurally related segments; "
    "fam_role describes a segment's role in that family; variation describes how "
    "a family member differs; texture summarizes the layering pattern; change "
    "describes the transition from the preceding segment. Each roles item uses "
    "instrument:register:density:energy, describing the instrument, pitch range, "
    "note activity, and playing intensity in that order."
)

DEFAULT_INSTRUCTION = FULL_SEQUENCE_INSTRUCTION


def get_system_instruction(task_type: str) -> str:
    """Return the system instruction for the requested training/inference stage."""
    if task_type == "plan":
        instruction = PLAN_INSTRUCTION
    elif task_type == "layout2audio":
        instruction = LAYOUT2AUDIO_INSTRUCTION
    elif task_type == "semantic":
        instruction = CODES_INSTRUCTION
    elif task_type == "prompt2audio":
        instruction = PROMPT2AUDIO_INSTRUCTION
    elif task_type == "uni":
        instruction = FULL_SEQUENCE_INSTRUCTION
    else:
        raise ValueError(f"Unknown task_type: {task_type!r}")
    if task_type in {"plan", "uni"}:
        instruction += MUSICLAYOUT_FIELD_GUIDE
    return instruction


def format_cot_text(metadata: dict) -> str:
    """Format CoT metadata as ACE-Step's <think> block.

    Args:
        metadata: Dict with keys: bpm, caption, duration, genres, keyscale, language, timesignature

    Returns:
        String like "<think>\\nbpm: 120\\ncaption: ...\\n</think>"
    """
    lines = ["<think>"]
    for key in (
        "bpm",
        "caption",
        "duration",
        "genres",
        "keyscale",
        "language",
        "timesignature",
    ):
        if key in metadata and metadata[key] is not None:
            lines.append(f"{key}: {metadata[key]}")
    lines.append("</think>")
    return "\n".join(lines)


def _strip_layout_wrappers(plan_text: str) -> str:
    """Remove outer <layout> wrappers while preserving inner content.

    Training records usually store the layout body without wrappers, while
    generated/cached plans often store a full <layout>...</layout> block. Accept
    both representations so audio-prefix construction never nests layout tags.
    """
    if not plan_text:
        return ""

    text = str(plan_text).strip()
    if text.startswith("<layout>") and text.endswith("</layout>"):
        text = text[len("<layout>") : -len("</layout>")]
    return text.strip()


def _extract_think_inner_lines(cot_text: str) -> list[str]:
    """Extract inner lines from a possibly-tagged <think> block."""
    if not cot_text:
        return []

    text = cot_text.strip()
    if text.startswith("<think>") and text.endswith("</think>"):
        text = text[len("<think>") : -len("</think>")]
    return [line for line in text.strip().splitlines() if line.strip()]


def format_think_with_layout(cot_text: str, plan_text: str) -> str:
    """Compose assistant text with standalone <think> followed by <layout>."""
    metadata_lines = _extract_think_inner_lines(cot_text)

    # Strip an optional layout marker from cached CoT text.
    layout_idx = next(
        (idx for idx, line in enumerate(metadata_lines) if line.strip() == "layout:"),
        None,
    )
    if layout_idx is not None:
        metadata_lines = metadata_lines[:layout_idx]

    normalized_plan = _strip_layout_wrappers(plan_text)
    plan_lines = normalized_plan.splitlines() if normalized_plan else []

    lines = ["<think>"]
    lines.extend(metadata_lines)
    lines.append("</think>")
    if plan_lines:
        lines.append("<layout>")
        lines.extend(plan_lines)
        lines.append("</layout>")
    return "\n".join(lines)


def format_think_only(cot_text: str) -> str:
    """Compose assistant text with a standalone <think> block and no layout."""
    metadata_lines = _extract_think_inner_lines(cot_text)
    lines = ["<think>"]
    lines.extend(metadata_lines)
    lines.append("</think>")
    return "\n".join(lines)


def format_audio_codes(codes: list[int]) -> str:
    """Format audio code integers as ACE-Step token strings.

    Args:
        codes: List of integers 0-63999.

    Returns:
        String like "<|audio_code_12345|><|audio_code_67890|>..."
    """
    return "".join(f"<|audio_code_{c}|>" for c in codes)


def build_chat_messages(
    caption: str,
    lyrics: str,
    cot_text: str,
    plan_text: str,
    audio_codes_str: str,
    task_type: str,
) -> list[dict]:
    """Build chat messages for the training sequence.

    The assistant response contains the task prefix plus any supervised suffix.
    Task-specific label masking controls which tokens receive loss.
    """
    system_msg = (
        f"# Instruction\n"
        f"{get_system_instruction(task_type)}\n\n"
    )
    user_msg = f"# Caption\n{caption}\n\n# Lyric\n{lyrics}\n"

    # Build assistant response.
    if task_type == "prompt2audio":
        think_text = format_think_only(cot_text=cot_text)
    else:
        think_text = format_think_with_layout(cot_text=cot_text, plan_text=plan_text)
    assistant_parts = [think_text]
    if task_type != "plan":
        # Include audio codes for audio-generation and unified tasks.
        assistant_parts.append(audio_codes_str)
    assistant_msg = "\n".join(assistant_parts)

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": assistant_msg},
    ]


def replace_cot_caption(cot_text: str, caption: str) -> str:
    """Replace the caption line in a formatted CoT block."""
    lines = str(cot_text or "").splitlines()
    for index, line in enumerate(lines):
        if line.startswith("caption:"):
            lines[index] = f"caption: {caption}"
            return "\n".join(lines)
    if lines and lines[0].strip() == "<think>":
        lines.insert(1, f"caption: {caption}")
        return "\n".join(lines)
    return cot_text


def _resolve_record_captions(record: dict, task_type: str) -> tuple[str, str]:
    """Select task-specific input and CoT captions when available."""
    if task_type in {"layout2audio", "semantic", "prompt2audio"}:
        caption = record.get("caption_layout2audio", record["caption"])
        cot_caption = record.get("caption_cot_layout2audio", caption)
    else:
        caption = record.get("caption_plan", record["caption"])
        cot_caption = record.get("caption_cot_plan", caption)
    return str(caption), str(cot_caption)


def _find_assistant_boundaries(
    tokenizer,
    messages: list[dict],
    full_ids: torch.Tensor,
) -> Tuple[int, int]:
    """Find the token index range of the assistant response.

    Strategy: tokenize the prompt (system + user + generation prompt) without
    the assistant content, then the assistant portion starts right after.

    Returns:
        (start_idx, end_idx) — the assistant response occupies full_ids[start_idx:end_idx].
    """
    # Build prompt-only (no assistant content)
    prompt_messages = [m for m in messages if m["role"] != "assistant"]
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt")[
        "input_ids"
    ][0]
    start_idx = len(prompt_ids)
    end_idx = len(full_ids)
    return start_idx, end_idx


def _text_span_to_token_offsets(
    tokenizer,
    assistant_text: str,
    assistant_ids: torch.Tensor,
    char_start: int,
    char_end: int,
) -> Tuple[int, int]:
    """Convert a character span in assistant text to assistant-relative tokens."""
    if char_start < 0 or char_end < 0 or char_end <= char_start:
        return 0, 0

    start_ids = tokenizer(
        assistant_text[:char_start], add_special_tokens=False, return_tensors="pt"
    )["input_ids"][0]
    end_ids = tokenizer(
        assistant_text[:char_end], add_special_tokens=False, return_tensors="pt"
    )["input_ids"][0]
    start_offset = min(len(start_ids), len(assistant_ids))
    end_offset = min(len(end_ids), len(assistant_ids))
    if end_offset < start_offset:
        return 0, 0
    return start_offset, end_offset


def _find_think_span_in_assistant(
    tokenizer,
    assistant_text: str,
    assistant_ids: torch.Tensor,
) -> Tuple[int, int]:
    """Find [start, end) token offsets for the <think>...</think> block."""
    think_start = assistant_text.find("<think>")
    think_end = assistant_text.find("</think>")
    if think_start == -1 or think_end == -1 or think_start > think_end:
        return 0, 0
    return _text_span_to_token_offsets(
        tokenizer,
        assistant_text,
        assistant_ids,
        think_start,
        think_end + len("</think>"),
    )


def _find_layout_span_in_assistant(
    tokenizer,
    assistant_text: str,
    assistant_ids: torch.Tensor,
) -> Tuple[int, int]:
    """Find [start, end) token offsets for the <layout>...</layout> block."""
    layout_start = assistant_text.find("<layout>")
    layout_end = assistant_text.find("</layout>")
    if layout_start == -1 or layout_end == -1 or layout_start > layout_end:
        return 0, 0

    return _text_span_to_token_offsets(
        tokenizer,
        assistant_text,
        assistant_ids,
        layout_start,
        layout_end + len("</layout>"),
    )


def _find_audio_span_in_assistant(
    tokenizer,
    assistant_text: str,
    assistant_ids: torch.Tensor,
) -> Tuple[int, int]:
    """Find [start, end) token offsets for trailing audio code tokens."""
    layout_end = assistant_text.find("</layout>")
    if layout_end != -1:
        char_start = layout_end + len("</layout>")
    else:
        think_end = assistant_text.find("</think>")
        if think_end == -1:
            return 0, 0
        char_start = think_end + len("</think>")
    while char_start < len(assistant_text) and assistant_text[char_start].isspace():
        char_start += 1
    if char_start >= len(assistant_text):
        return 0, 0

    return _text_span_to_token_offsets(
        tokenizer,
        assistant_text,
        assistant_ids,
        char_start,
        len(assistant_text),
    )


def build_training_sequence(
    record: dict,
    tokenizer,
    task_type: str,
    max_seq_len: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Backward-compatible wrapper returning only (input_ids, labels)."""
    features = build_training_features(
        record=record,
        tokenizer=tokenizer,
        task_type=task_type,
        max_seq_len=max_seq_len,
    )
    return features["input_ids"], features["labels"]


def build_training_features(
    record: dict,
    tokenizer,
    task_type: str,
    max_seq_len: int = 4096,
    plan_text_override: str | None = None,
    cot_text_override: str | None = None,
    train_think_loss: bool = False,
) -> Dict[str, torch.Tensor]:
    """Build a (input_ids, labels) pair for one training sample.

    Args:
        record: Training record from build_training_data.py output.
        tokenizer: Qwen3 tokenizer (with plan special tokens added).
        task_type: "plan", "layout2audio", "semantic", "prompt2audio", or "uni".
        max_seq_len: Maximum sequence length (truncate if exceeded).

    Returns:
        Dict with:
          - input_ids: (seq_len,)
          - labels: (seq_len,)
          - think_mask/layout_mask/audio_mask/assistant_mask: explicit assistant
            region masks.
          - uni_plan_mask: backward-compatible alias for layout_mask.
          - layout_start_mask: (seq_len,) bool mask marking the first plan token
            position in assistant text for boundary-aware plan weighting.
    """
    caption, cot_caption = _resolve_record_captions(record, task_type)
    lyrics = record.get("lyrics", "")
    cot_metadata = dict(record["cot_metadata"])
    cot_metadata["caption"] = cot_caption
    plan_text = plan_text_override or record["plan_text"]
    audio_codes = record.get("audio_codes", [])

    # Format components
    cot_text = cot_text_override or format_cot_text(cot_metadata)
    if cot_text_override:
        cot_text = replace_cot_caption(cot_text, cot_caption)
    audio_codes_str = format_audio_codes(audio_codes)

    # Build messages
    messages = build_chat_messages(
        caption=caption,
        lyrics=lyrics,
        cot_text=cot_text,
        plan_text=plan_text,
        audio_codes_str=audio_codes_str,
        task_type=task_type,
    )

    # Tokenize full sequence
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    encoding = tokenizer(full_text, add_special_tokens=False, return_tensors="pt")
    input_ids = encoding["input_ids"][0]

    # Truncate if needed
    if len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]

    # Build labels: start with all IGNORE_ID
    labels = torch.full_like(input_ids, IGNORE_ID)

    # Find assistant boundaries
    assistant_start, assistant_end = _find_assistant_boundaries(
        tokenizer, messages, input_ids
    )
    assistant_end = min(assistant_end, len(input_ids))

    # The assistant text for plan boundary detection
    assistant_msg = messages[-1]["content"]

    uni_plan_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    layout_start_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    assistant_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    think_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    layout_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    audio_mask = torch.zeros_like(input_ids, dtype=torch.bool)

    assistant_mask[assistant_start:assistant_end] = True

    assistant_ids = input_ids[assistant_start:assistant_end]
    think_start_offset, think_end_offset = _find_think_span_in_assistant(
        tokenizer, assistant_msg, assistant_ids
    )
    layout_start_offset, layout_end_offset = _find_layout_span_in_assistant(
        tokenizer, assistant_msg, assistant_ids
    )
    audio_start_offset, audio_end_offset = _find_audio_span_in_assistant(
        tokenizer, assistant_msg, assistant_ids
    )

    think_start_abs = min(assistant_start + think_start_offset, assistant_end)
    think_end_abs = min(assistant_start + think_end_offset, assistant_end)
    layout_start_abs = min(assistant_start + layout_start_offset, assistant_end)
    layout_end_abs = min(assistant_start + layout_end_offset, assistant_end)
    audio_start_abs = min(assistant_start + audio_start_offset, assistant_end)
    audio_end_abs = min(assistant_start + audio_end_offset, assistant_end)

    think_mask[think_start_abs:think_end_abs] = think_end_abs > think_start_abs
    layout_mask[layout_start_abs:layout_end_abs] = layout_end_abs > layout_start_abs
    audio_mask[audio_start_abs:audio_end_abs] = audio_end_abs > audio_start_abs
    uni_plan_mask = layout_mask.clone()
    if layout_end_abs > layout_start_abs:
        layout_start_mask[layout_start_abs] = True

    if task_type == "plan":
        # Loss on layout only by default. CoT is context, not target.
        supervised_mask = layout_mask.clone()
        if train_think_loss:
            supervised_mask = supervised_mask | think_mask
        labels[supervised_mask] = input_ids[supervised_mask]

    elif task_type in {"layout2audio", "semantic", "prompt2audio"}:
        # Loss on audio codes only. Think/layout tokens are prefix context.
        labels[audio_mask] = input_ids[audio_mask]

    elif task_type == "uni":
        # End-to-end objective: layout then audio; CoT remains masked by default.
        supervised_mask = layout_mask | audio_mask
        if train_think_loss:
            supervised_mask = supervised_mask | think_mask
        labels[supervised_mask] = input_ids[supervised_mask]

    else:
        raise ValueError(f"Unknown task_type: {task_type!r}")

    return {
        "input_ids": input_ids,
        "labels": labels,
        "assistant_mask": assistant_mask,
        "think_mask": think_mask,
        "layout_mask": layout_mask,
        "audio_mask": audio_mask,
        "uni_plan_mask": uni_plan_mask,
        "layout_start_mask": layout_start_mask,
    }
