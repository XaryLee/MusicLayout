#!/usr/bin/env python3
"""Run common-min boundary metrics on a frozen sample or full manifest.

Paper correspondence — §Experiments ``Evaluation Metrics``: every system uses
the same frozen item list and zero-to-common-minimum paired clips, then calls
the acoustic segmentation procedure with the paper's 0.5- and 3-second
tolerance windows. The manifest joins by item identifier, never directory order.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from audio_boundary import DEFAULT_CONFIG, compute_paired_metrics


def load_samples(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_tasks(
    primary_root: Path,
    layout_root: Path,
    samples: list[dict],
    excluded_systems: set[str],
) -> list[tuple]:
    tasks = []
    by_dataset: dict[str, list[dict]] = {}
    for row in samples:
        by_dataset.setdefault(row["dataset"], []).append(row)
    for dataset, rows in sorted(by_dataset.items()):
        systems = sorted(
            path.name for path in (primary_root / dataset).iterdir()
            if path.is_dir()
            and path.name != "reference"
            and path.name not in excluded_systems
        )
        if (
            "musiclayout_layout_duration" not in excluded_systems
            and "musiclayout_layout_duration" not in systems
        ):
            systems.append("musiclayout_layout_duration")
        for row in rows:
            filename = row["filename"]
            gt_path = primary_root / dataset / "reference" / filename
            for system in systems:
                root = layout_root if system == "musiclayout_layout_duration" else primary_root
                gen_path = root / dataset / system / filename
                if not gt_path.is_file() or not gen_path.is_file():
                    raise FileNotFoundError(f"missing pair: {gt_path} / {gen_path}")
                tasks.append((dataset, system, row["sample_id"], str(gt_path), str(gen_path)))
    return tasks


def evaluate(task: tuple) -> dict:
    dataset, system, sample_id, gt_path, gen_path = task
    config = dict(DEFAULT_CONFIG)
    config["crop_pair_to_common_min"] = True
    result = compute_paired_metrics(gt_path, gen_path, config)
    result.update({"dataset": dataset, "system": system, "sample_id": sample_id,
                   "gt_audio": gt_path, "gen_audio": gen_path, "status": "ok",
                   "duration_policy": "crop_from_zero_to_common_min"})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-root", type=Path, required=True)
    parser.add_argument("--layout-root", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exclude-system", action="append", default=[])
    parser.add_argument("--workers", type=int, default=max(1, min(64, os.cpu_count() or 1)))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "boundary_results.jsonl"
    completed = set()
    if results_path.is_file():
        for line in results_path.read_text().splitlines():
            row = json.loads(line)
            if row.get("status") == "ok":
                completed.add((row["dataset"], row["system"], row["sample_id"]))
    tasks = [task for task in build_tasks(
        args.primary_root, args.layout_root, load_samples(args.samples),
        set(args.exclude_system),
    ) if task[:3] not in completed]

    with results_path.open("a") as handle, ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(evaluate, task): task for task in tasks}
        for index, future in enumerate(as_completed(futures), 1):
            task = futures[future]
            try:
                row = future.result()
            except Exception as error:
                row = {"dataset": task[0], "system": task[1], "sample_id": task[2],
                       "status": "error", "error": repr(error)}
            handle.write(json.dumps(row, allow_nan=False) + "\n")
            handle.flush()
            if index % 25 == 0 or index == len(tasks):
                print(f"completed {index}/{len(tasks)}", flush=True)

    rows = [json.loads(line) for line in results_path.read_text().splitlines()]
    ok = [row for row in rows if row.get("status") == "ok"]
    errors = [row for row in rows if row.get("status") != "ok"]
    aggregate = []
    groups = sorted({(row["dataset"], row["system"]) for row in ok})
    for dataset, system in groups:
        subset = [row for row in ok if row["dataset"] == dataset and row["system"] == system]
        aggregate.append({
            "dataset": dataset, "system": system, "n": len(subset),
            "F_0.5": sum(row["F_0.5"] for row in subset) / len(subset),
            "F_3.0": sum(row["F_3.0"] for row in subset) / len(subset),
        })
    dataset_counts = {}
    for row in load_samples(args.samples):
        dataset_counts[row["dataset"]] = dataset_counts.get(row["dataset"], 0) + 1
    summary = {"sample_manifest": str(args.samples),
               "sample_count_by_dataset": dataset_counts,
               "excluded_systems": sorted(set(args.exclude_system)),
               "duration_policy": "crop_from_zero_to_common_min", "results": aggregate,
               "error_count": len(errors), "errors": errors}
    (args.output_dir / "aggregate.json").write_text(json.dumps(summary, indent=2) + "\n")
    if errors:
        raise RuntimeError(f"{len(errors)} boundary tasks failed")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
