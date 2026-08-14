#!/usr/bin/env python3
"""Measure system-to-GT distances in the full standardized 26-D SCM space.

Paper correspondence — §Experiments ``Evaluation Metrics``: the reported SCM
comparison standardizes the 26 descriptors jointly within each dataset, then
uses Energy Distance between a system's and GT's complete descriptor sets.
Frechet and sliced-Wasserstein values are diagnostics, not the primary score.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import sqrtm
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

from compute_scm import SCM_COLUMNS, SYSTEM_LABELS


PRIORITY_SYSTEMS = (
    "musiclayout_manifest_duration",
    "musiclayout_gt_layout",
    "musiclayout_shuffled_layout",
    "acestep_1p5",
)


def frechet_distance(reference: np.ndarray, generated: np.ndarray) -> float:
    mean_ref, mean_gen = reference.mean(axis=0), generated.mean(axis=0)
    cov_ref = np.cov(reference, rowvar=False)
    cov_gen = np.cov(generated, rowvar=False)
    regularizer = 1e-6 * np.eye(reference.shape[1])
    cov_ref = cov_ref + regularizer
    cov_gen = cov_gen + regularizer
    covariance_mean = sqrtm(cov_ref @ cov_gen)
    if np.iscomplexobj(covariance_mean):
        covariance_mean = covariance_mean.real
    value = (
        np.sum((mean_ref - mean_gen) ** 2)
        + np.trace(cov_ref + cov_gen - 2.0 * covariance_mean)
    )
    return float(max(value, 0.0))


def energy_distance(reference: np.ndarray, generated: np.ndarray) -> float:
    cross = cdist(reference, generated).mean()
    within_ref = cdist(reference, reference).mean()
    within_gen = cdist(generated, generated).mean()
    return float(max(2.0 * cross - within_ref - within_gen, 0.0))


def sliced_wasserstein(
    reference: np.ndarray, generated: np.ndarray, *, seed: int, projections: int = 4096
) -> float:
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(projections, reference.shape[1]))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    projected_ref = np.sort(reference @ directions.T, axis=0)
    projected_gen = np.sort(generated @ directions.T, axis=0)
    return float(np.mean(np.abs(projected_ref - projected_gen)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--all-systems", action="store_true")
    args = parser.parse_args()

    results = []
    for dataset in ("freemidi", "midicaps", "muchin"):
        frame = pd.read_csv(args.input_dir / f"structural_complexity_pca_{dataset}.csv")
        matrix = frame.loc[:, SCM_COLUMNS].replace([np.inf, -np.inf], np.nan)
        matrix = matrix.fillna(matrix.median())
        standardized = StandardScaler().fit_transform(matrix)
        frame = frame.copy()
        frame["_index"] = np.arange(len(frame))
        reference = standardized[frame.system.eq("reference")]
        if not len(reference):
            raise ValueError(f"{dataset}: no GT vectors")
        systems = (
            sorted(set(frame.system) - {"reference"})
            if args.all_systems else PRIORITY_SYSTEMS
        )
        for system in systems:
            mask = frame.system.eq(system)
            if not mask.any():
                continue
            generated = standardized[mask]
            if len(generated) != len(reference):
                raise ValueError(
                    f"{dataset}/{system}: expected {len(reference)} vectors, "
                    f"got {len(generated)}"
                )
            results.append({
                "dataset": dataset,
                "system": system,
                "display_name": SYSTEM_LABELS.get(system, system),
                "n_reference": len(reference),
                "n_system": len(generated),
                "frechet_26d": frechet_distance(reference, generated),
                "energy_26d": energy_distance(reference, generated),
                "sliced_wasserstein_26d": sliced_wasserstein(
                    reference, generated, seed=args.seed
                ),
            })

    output = pd.DataFrame(results)
    for metric in ("frechet_26d", "energy_26d", "sliced_wasserstein_26d"):
        output[f"rank_{metric}"] = output.groupby("dataset")[metric].rank(method="min")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    args.output.with_suffix(".json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
