#!/usr/bin/env python3
"""Create a Stage-1-safe ACE-Step training JSONL.

Paper correspondence — §Experiments ``Implementation Details``: remove only
examples whose plan-training sequence exceeds the reported 4,096-token context
window, then split the remaining artifact. This preserves the valid c/l/a
alignment and avoids a length-dependent split bias.

Drops rows whose plan-task supervised layout labels are truncated under the
configured max sequence length. This preserves the full artifact separately
while matching the musiclayout paper-training data entry convention.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from musiclayout.format_chat import build_training_features
from musiclayout.layout_lm import PLAN_SPECIAL_TOKENS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Source training JSONL")
    parser.add_argument("--output", required=True, help="Stage-1-safe output JSONL")
    parser.add_argument(
        "--tokenizer",
        default="third_party/ACE-Step-1.5/checkpoints/acestep-5Hz-lm-1.7B",
        help="Tokenizer/checkpoint path",
    )
    parser.add_argument("--max-seq-len", type=int, default=4096)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    tokenizer.add_special_tokens({"additional_special_tokens": PLAN_SPECIAL_TOKENS})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    input_path = Path(args.input)
    output_path = Path(args.output)
    report_path = Path(str(output_path) + ".dropped_stage1_plan_truncation.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    dropped = 0
    with input_path.open() as fin, output_path.open("w") as fout, report_path.open("w") as frep:
        for row_index, line in enumerate(fin):
            if not line.strip():
                continue
            record = json.loads(line)
            full = build_training_features(
                record,
                tokenizer,
                task_type="plan",
                max_seq_len=10**9,
            )
            truncated = build_training_features(
                record,
                tokenizer,
                task_type="plan",
                max_seq_len=args.max_seq_len,
            )
            full_labels = int((full["labels"] != -100).sum().item())
            retained_labels = int((truncated["labels"] != -100).sum().item())
            if retained_labels < full_labels:
                dropped += 1
                frep.write(
                    json.dumps(
                        {
                            "row_index": row_index,
                            "song_id": record.get("song_id"),
                            "split": record.get("split"),
                            "schema_version": record.get("schema_version"),
                            "full_plan_labels": full_labels,
                            "retained_plan_labels": retained_labels,
                            "lost_plan_labels": full_labels - retained_labels,
                            "input_len": int(full["input_ids"].numel()),
                            "plan_chars": len(str(record.get("plan_text") or "")),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                continue
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1

    print(
        json.dumps(
            {
                "input": str(input_path),
                "output": str(output_path),
                "report": str(report_path),
                "kept": kept,
                "dropped": dropped,
                "max_seq_len": args.max_seq_len,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
