#!/usr/bin/env python3
"""Compute paper-aligned structural-complexity vectors and PCA figures.

Paper correspondence — §Experiments ``Evaluation Metrics`` and ``Structural
Effects of Layout Manipulation``: this is the SCM analysis used to quantify
long-range structural distributions. ``audio_graph`` creates the fused audio
graph; ``dmscom_hierarchy`` derives its multiscale hierarchy; ``compute_scm``
extracts the 26 descriptors; per-dataset PCA is visualization only.

The implementation follows de Berardinis et al. (2022): audio is represented
as a fused recurrence/proximity graph, multiresolution community partitions
form a monotonic hierarchy, and every hierarchy is summarized by the 26 SCM
descriptors used by the paper.  PCA is fitted independently per dataset after
z-scoring the 26 descriptors across GT and all systems.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import librosa
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


PAPER_DOI = "10.1109/TASLP.2022.3178203"
DEFAULT_DATASETS = ("freemidi", "midicaps", "muchin")
DEFAULT_SEED = 20260721
DATASET_LABELS = {"freemidi": "FreeMIDI", "midicaps": "MidiCaps", "muchin": "MuChin"}
SYSTEM_LABELS = {
    "reference": "GT",
    "musicgen_large": "MusicGen-large",
    "acestep_1p5": "ACE-Step-1.5",
    "acestep_xl_turbo": "ACE-Step-xl-turbo",
    "stableaudio3_medium": "Stable Audio 3-medium",
    "musiclayout_manifest_duration": "MusicLayout",
    "musiclayout_layout_duration": "MusicLayout (layout duration)",
    "musiclayout_gt_layout": "MusicLayout (GT layout)",
    "musiclayout_shuffled_layout": "MusicLayout (shuffled layout)",
    "finetuned_acestep_1p5": "Finetuned ACE-Step-1.5",
}
SCM_COLUMNS = (
    "r_min", "r_max", "Depth", "Depth_relative",
    "Num_communities", "Num_communities_relative",
    "Num_splits", "Num_splits_relative",
    "FI_mean_M", "FI_mean_SD", "FI_mean_CV",
    "FI_min_M", "FI_min_SD", "FI_min_CV",
    "FI_max_M", "FI_max_SD", "FI_max_CV", "SF",
    "Prop_nonsing_M", "Prop_nonsing_SD", "Prop_nonsing_CV",
    "Prop_nonsing_SampEn", "Size_nonsing_M", "Size_nonsing_SD",
    "Size_nonsing_CV", "Size_nonsing_SampEn",
)


def _sample_entropy(values: np.ndarray, m: int = 2) -> float:
    if len(values) < m + 2:
        return 0.0
    tolerance = 0.2 * float(np.std(values))
    if tolerance <= 0:
        return 0.0

    def matches(width: int) -> int:
        templates = np.asarray(
            [values[i : i + width] for i in range(len(values) - width + 1)]
        )
        count = 0
        for i in range(len(templates) - 1):
            distance = np.max(np.abs(templates[i + 1 :] - templates[i]), axis=1)
            count += int(np.sum(distance <= tolerance))
        return count

    before = matches(m)
    after = matches(m + 1)
    if before == 0 or after == 0:
        return 0.0
    return float(-math.log(after / before))


def _aggregates(values: Iterable[float]) -> tuple[float, float, float, float]:
    array = np.asarray(list(values), dtype=float)
    if not len(array):
        return 0.0, 0.0, 0.0, 0.0
    mean = float(np.mean(array))
    std = float(np.std(array))
    cv = std / mean if mean else 0.0
    return mean, std, cv, _sample_entropy(array)


def _communities(labels: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(labels == value) for value in np.unique(labels)]


def _refine(parent: np.ndarray, child: np.ndarray) -> np.ndarray:
    pairs = np.stack([parent, child], axis=1)
    _, labels = np.unique(pairs, axis=0, return_inverse=True)
    return labels.astype(np.int32)


def compute_scm(labels_by_level: list[np.ndarray], r_min: float, r_max: float) -> dict:
    hierarchy = [_communities(labels) for labels in labels_by_level]
    node_count = len(labels_by_level[0])
    depth = len(hierarchy)
    community_counts = [len(level) for level in hierarchy]
    total_communities = sum(community_counts)
    max_communities = max(1, sum(node_count - i for i in range(depth)))
    split_counts = [
        max(0, community_counts[i + 1] - community_counts[i])
        for i in range(depth - 1)
    ]

    result = {
        "r_min": float(r_min),
        "r_max": float(r_max),
        "Depth": float(depth),
        "Depth_relative": float(depth / max(node_count, 1)),
        "Num_communities": float(total_communities),
        "Num_communities_relative": float(total_communities / max_communities),
        "Num_splits": float(sum(split_counts)),
        "Num_splits_relative": float(sum(split_counts) / max(node_count - 1, 1)),
    }

    level_fi: list[tuple[float, float, float]] = []
    for level_index in range(depth - 1):
        parent_labels = labels_by_level[level_index]
        child_labels = labels_by_level[level_index + 1]
        values = []
        for parent_id in np.unique(parent_labels):
            mask = parent_labels == parent_id
            sizes = np.unique(child_labels[mask], return_counts=True)[1].astype(float)
            if len(sizes) < 2:
                continue
            share = sizes.sum() / len(sizes)
            max_size = sizes.sum() - len(sizes) + 1
            denominator = (max_size - share) ** 2 + (len(sizes) - 1) * (1 - share) ** 2
            values.append(float(np.sum((sizes - share) ** 2) / denominator) if denominator else 0.0)
        level_fi.append(
            (float(np.mean(values)), float(np.min(values)), float(np.max(values)))
            if values else (0.0, 0.0, 0.0)
        )
    for name, index in (("mean", 0), ("min", 1), ("max", 2)):
        mean, std, cv, _ = _aggregates(row[index] for row in level_fi)
        result.update({f"FI_{name}_M": mean, f"FI_{name}_SD": std, f"FI_{name}_CV": cv})

    first_singleton = np.full(node_count, depth - 1, dtype=float)
    for level_index, labels in enumerate(labels_by_level):
        _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
        first_singleton[(counts[inverse] == 1) & (first_singleton == depth - 1)] = level_index
    result["SF"] = float(np.mean(first_singleton / max(depth - 1, 1)))

    nonsingleton_proportions = []
    nonsingleton_size_proportions = []
    for level in hierarchy:
        sizes = np.asarray([len(group) for group in level], dtype=float)
        nonsingleton_proportions.append(float(np.mean(sizes > 1)))
        nonsingleton_size_proportions.append(float(sizes[sizes > 1].sum() / max(sizes.sum(), 1)))
    for prefix, values in (
        ("Prop_nonsing", nonsingleton_proportions),
        ("Size_nonsing", nonsingleton_size_proportions),
    ):
        mean, std, cv, entropy = _aggregates(values)
        result.update({
            f"{prefix}_M": mean, f"{prefix}_SD": std,
            f"{prefix}_CV": cv, f"{prefix}_SampEn": entropy,
        })
    return result


def audio_graph(path: Path, sample_rate: int = 22050) -> nx.Graph:
    audio, _ = librosa.load(path, sr=sample_rate, mono=True)
    if not np.any(np.isfinite(audio)) or np.max(np.abs(audio)) == 0:
        raise ValueError("silent or invalid audio")
    hop_length = 512
    chroma = librosa.feature.chroma_cqt(y=audio, sr=sample_rate, hop_length=hop_length)
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13, hop_length=hop_length)
    _, beat_frames = librosa.beat.beat_track(y=audio, sr=sample_rate, hop_length=hop_length)
    beat_frames = np.unique(np.concatenate([[0], np.asarray(beat_frames, dtype=int), [chroma.shape[1]]]))
    if len(beat_frames) < 5:
        beat_frames = np.linspace(0, chroma.shape[1], min(64, chroma.shape[1]) + 1, dtype=int)
    chroma_sync = librosa.util.sync(chroma, beat_frames, aggregate=np.median, pad=False)
    mfcc_sync = librosa.util.sync(mfcc, beat_frames, aggregate=np.median, pad=False)
    frame_count = min(chroma_sync.shape[1], mfcc_sync.shape[1])
    if frame_count < 3:
        raise ValueError("too few synchronized frames")
    chroma_sync = chroma_sync[:, :frame_count]
    mfcc_sync = mfcc_sync[:, :frame_count]

    if frame_count <= 4:
        # librosa's recurrence exclusion-width validation has no usable
        # neighborhood at these minimum supported frame counts. The temporal
        # path below remains well-defined, so use it without recurrence edges.
        recurrence = np.zeros((frame_count, frame_count), dtype=float)
    else:
        width = max(1, min(9, frame_count // 10))
        recurrence = librosa.segment.recurrence_matrix(
            chroma_sync, k=max(2, min(20, 2 * int(np.ceil(np.sqrt(frame_count))))),
            width=width, metric="cosine", sym=True, mode="affinity",
        ).astype(float)
    distances = np.linalg.norm(np.diff(mfcc_sync, axis=1), axis=0)
    positive = distances[distances > 0]
    scale = float(np.median(positive)) if len(positive) else 1.0
    path_weights = np.exp(-distances / max(scale, np.finfo(float).eps))
    path = np.zeros_like(recurrence)
    indexes = np.arange(frame_count - 1)
    path[indexes, indexes + 1] = path_weights
    path[indexes + 1, indexes] = path_weights
    degree_rec = recurrence.sum(axis=1)
    degree_path = path.sum(axis=1)
    degree_total = degree_rec + degree_path
    denominator = float(np.dot(degree_total, degree_total))
    mix = float(np.dot(degree_path, degree_total) / denominator) if denominator else 0.5
    adjacency = mix * recurrence + (1.0 - mix) * path
    np.fill_diagonal(adjacency, 0.0)
    graph = nx.from_numpy_array(adjacency)
    graph.remove_edges_from((u, v) for u, v, data in graph.edges(data=True) if data["weight"] <= 0)
    return graph


def dmscom_hierarchy(graph: nx.Graph, seed: int) -> tuple[list[np.ndarray], float, float]:
    node_count = graph.number_of_nodes()
    if node_count < 2:
        labels = np.zeros(node_count, dtype=np.int32)
        return [labels], 0.0, 0.0

    gamma_min = 1.0
    while gamma_min > 1e-6:
        partition = nx.community.louvain_communities(graph, weight="weight", resolution=gamma_min, seed=seed)
        if len(partition) == 1:
            break
        gamma_min /= 2.0
    gamma_max = 1.0
    while gamma_max < 1e6:
        partition = nx.community.louvain_communities(graph, weight="weight", resolution=gamma_max, seed=seed)
        if len(partition) == node_count:
            break
        gamma_max *= 2.0

    resolutions = np.geomspace(gamma_min, gamma_max, 32)
    root = np.zeros(node_count, dtype=np.int32)
    levels = [root]
    for resolution in resolutions[1:]:
        communities = nx.community.louvain_communities(
            graph, weight="weight", resolution=float(resolution), seed=seed
        )
        labels = np.empty(node_count, dtype=np.int32)
        for label, nodes in enumerate(communities):
            labels[list(nodes)] = label
        labels = _refine(levels[-1], labels)
        if not np.array_equal(labels, levels[-1]):
            levels.append(labels)
        if len(np.unique(labels)) == node_count:
            break
    singleton = np.arange(node_count, dtype=np.int32)
    if not np.array_equal(levels[-1], singleton):
        levels.append(singleton)
    return levels, float(math.log10(gamma_min)), float(math.log10(gamma_max))


def process_audio(task: tuple[str, str, str, str, int]) -> dict:
    dataset, system, sample_id, path, seed = task
    graph = audio_graph(Path(path))
    levels, r_min, r_max = dmscom_hierarchy(graph, seed)
    result = compute_scm(levels, r_min, r_max)
    result.update({
        "dataset": dataset, "system": system, "sample_id": sample_id,
        "audio_path": path, "n_nodes": graph.number_of_nodes(),
        "n_levels": len(levels), "status": "ok",
    })
    return result


def sample_manifest(
    source_root: Path, output: Path, seed: int, count: int | None
) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for dataset_index, dataset in enumerate(DEFAULT_DATASETS):
        dataset_root = source_root / dataset
        systems = sorted(path.name for path in dataset_root.iterdir() if path.is_dir())
        filenames = None
        for system in systems:
            current = {path.name for path in (dataset_root / system).glob("*.wav")}
            filenames = current if filenames is None else filenames & current
        candidates = sorted(filenames or ())
        if count is not None and len(candidates) < count:
            raise ValueError(f"{dataset}: only {len(candidates)} complete items")
        chosen = candidates if count is None else sorted(
            rng.choice(candidates, size=count, replace=False).tolist()
        )
        for filename in chosen:
            rows.append({
                "dataset": dataset, "sample_id": Path(filename).stem,
                "filename": filename, "seed": seed,
                "candidate_count": len(candidates), "systems": systems,
                "dataset_seed_offset": dataset_index,
            })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return rows


def build_tasks(source_root: Path, samples: list[dict], seed: int) -> list[tuple]:
    tasks = []
    for row in samples:
        for system in row["systems"]:
            path = source_root / row["dataset"] / system / row["filename"]
            tasks.append((row["dataset"], system, row["sample_id"], str(path), seed))
    return tasks


def run_batch(tasks: list[tuple], output: Path, workers: int) -> None:
    completed = set()
    if output.is_file():
        for line in output.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("status") == "ok":
                completed.add((row["dataset"], row["system"], row["sample_id"]))
    remaining = [task for task in tasks if task[:3] not in completed]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as handle, ProcessPoolExecutor(max_workers=workers) as pool:
        future_tasks = {pool.submit(process_audio, task): task for task in remaining}
        for index, future in enumerate(as_completed(future_tasks), 1):
            task = future_tasks[future]
            try:
                row = future.result()
            except Exception as error:
                row = {
                    "dataset": task[0], "system": task[1], "sample_id": task[2],
                    "audio_path": task[3], "status": "error", "error": repr(error),
                }
            handle.write(json.dumps(row, allow_nan=False) + "\n")
            handle.flush()
            if index % 25 == 0 or index == len(remaining):
                print(f"completed {index}/{len(remaining)}", flush=True)


def plot_pca(results_path: Path, output_dir: Path) -> list[Path]:
    rows = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines()]
    frame = pd.DataFrame(row for row in rows if row.get("status") == "ok")
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    sns.set_theme(style="whitegrid", context="paper")
    for dataset in DEFAULT_DATASETS:
        subset = frame[frame.dataset == dataset].copy()
        counts = subset.groupby("system").sample_id.nunique()
        if counts.empty or counts.nunique() != 1:
            raise ValueError(f"{dataset}: incomplete PCA inputs: {counts.to_dict()}")
        n_per_system = int(counts.iloc[0])
        matrix = subset.loc[:, SCM_COLUMNS].replace([np.inf, -np.inf], np.nan)
        matrix = matrix.fillna(matrix.median())
        scaled = StandardScaler().fit_transform(matrix)
        pca = PCA(n_components=2, svd_solver="full")
        coordinates = pca.fit_transform(scaled)
        subset["PC1"], subset["PC2"] = coordinates[:, 0], coordinates[:, 1]

        systems = sorted(subset.system.unique(), key=lambda value: (value != "reference", value))
        palette = dict(zip(systems, sns.color_palette("tab10", n_colors=len(systems))))
        palette["reference"] = (0.05, 0.05, 0.05)
        figure, axis = plt.subplots(figsize=(10.5, 7.2), constrained_layout=True)
        for system in systems:
            system_rows = subset[subset.system == system]
            axis.scatter(
                system_rows.PC1, system_rows.PC2,
                s=17 if system != "reference" else 25,
                alpha=0.34 if system != "reference" else 0.62,
                color=palette[system], label=SYSTEM_LABELS.get(system, system),
                marker="X" if system == "reference" else "o", linewidths=0,
            )
            if len(system_rows) >= 10:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sns.kdeplot(
                        data=system_rows, x="PC1", y="PC2", ax=axis,
                        color=palette[system], levels=[0.35], linewidths=1.35,
                        thresh=0.05, warn_singular=False,
                    )
        variance = pca.explained_variance_ratio_ * 100
        axis.set_xlabel(f"PC1 ({variance[0]:.1f}% variance)")
        axis.set_ylabel(f"PC2 ({variance[1]:.1f}% variance)")
        axis.set_title(f"Structural Complexity Distribution - {DATASET_LABELS[dataset]}")
        axis.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        axis.grid(alpha=0.22)
        for extension in ("png", "pdf"):
            path = output_dir / f"structural_complexity_pca_{dataset}.{extension}"
            figure.savefig(path, dpi=300 if extension == "png" else None, bbox_inches="tight")
            outputs.append(path)
        plt.close(figure)
        subset.to_csv(output_dir / f"structural_complexity_pca_{dataset}.csv", index=False)
        metadata = {
            "dataset": dataset, "paper_doi": PAPER_DOI,
            "n_per_system": n_per_system,
            "systems": systems, "features": list(SCM_COLUMNS),
            "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "standardization": "StandardScaler fitted jointly to GT and all systems within dataset",
        }
        (output_dir / f"structural_complexity_pca_{dataset}.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument(
        "--all-items", action="store_true",
        help="Use the complete filename intersection instead of sampling.",
    )
    parser.add_argument("--workers", type=int, default=max(1, min(32, os.cpu_count() or 1)))
    parser.add_argument("--plot-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples_path = args.output_dir / "samples.jsonl"
    results_path = args.output_dir / "scm_results.jsonl"
    if not args.plot_only:
        samples = sample_manifest(
            args.source_root, samples_path, args.seed,
            None if args.all_items else args.count,
        )
        run_batch(build_tasks(args.source_root, samples, args.seed), results_path, args.workers)
    outputs = plot_pca(results_path, args.output_dir)
    print("\n".join(str(path) for path in outputs))


if __name__ == "__main__":
    main()
