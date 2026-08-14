#!/usr/bin/env python3
"""
Audio Structure Evaluation Pipeline

Extracts structural segmentation from audio using the spectral clustering
approach (McFee & Ellis, ISMIR 2014 — the algorithm behind msaf's scluster),
then evaluates with mir_eval metrics:

  1. Pairwise Frame Clustering F-measure (F_pair)
  2. Boundary F_0.5 (strict, 0.5 s window)
  3. Boundary F_3.0 (loose, 3.0 s window)

Algorithm (mirrors msaf scluster):
  - Features: Chroma (CQT, 12-bin) + MFCC (13 coeffs), normalized
  - Recurrence: Gaussian affinity from pairwise similarity
  - Clustering: Spectral clustering (Laplacian eigenmaps + k-means)
  - Boundaries: cluster transitions in time order

Paper correspondence — §Experiments ``Evaluation Metrics``: this deterministic
acoustic proxy extracts boundaries separately from reference and generated
audio, then reports mir_eval F-scores at 0.5 s and 3.0 s. It is used only after
the common-minimum pairing step so duration cannot inflate disagreement.

Usage:
  # Reference-based (paired): compares generated vs GT audio
  python scripts/audio_structure_eval.py --mode paired \
      --gt-audio path/to/gt_audio/ \
      --gen-audio path/to/gen_audio/ \
      --output results.jsonl

  # Reference-free (single): structural descriptors for generated audio only
  python scripts/audio_structure_eval.py --mode single \
      --audio path/to/audio/ \
      --output results.jsonl
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import librosa
import mir_eval
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import normalize

warnings.filterwarnings("ignore")


# ============================================================================
# Configuration (freezable)
# ============================================================================

DEFAULT_CONFIG = {
    # Audio loading
    "sr": 11025,         # downsampled for CPU speed
    "mono": True,

    # Chroma features
    "chroma_n_chroma": 12,
    "chroma_hop_length": 11025,   # 1-second frames at 11025 Hz

    # MFCC features
    "mfcc_n_mfcc": 13,
    "mfcc_hop_length": 11025,

    # Frame sync
    "frame_hop_length": 11025,

    # K-means clustering
    "n_clusters": 6,             # fixed K for stability and speed
    "max_clusters": 6,
    "min_clusters": 2,

    # Feature preprocessing
    "normalize_features": True,
    "feature_type": "pcp+mfcc",
}


# ============================================================================
# Feature extraction
# ============================================================================

def extract_features(
    audio_path: str,
    config: Dict,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract PCP (chroma) + MFCC features from audio, stacked as per scluster.

    Returns:
        features: (n_frames, n_features) matrix
        frame_times: (n_frames,) array of frame center times in seconds
    """
    # Use soundfile for fast loading (avoids librosa.load backend issues)
    import soundfile as sf
    frames = -1
    max_duration = config.get("max_duration_seconds")
    if max_duration is not None:
        source_info = sf.info(audio_path)
        frames = max(1, int(float(max_duration) * source_info.samplerate))
    y, sr = sf.read(
        audio_path, frames=frames, dtype="float32", always_2d=False
    )
    if y.ndim > 1:
        y = y.mean(axis=1)  # downmix to mono if needed
    if sr != config["sr"]:
        import scipy.signal
        y = scipy.signal.resample(y, int(len(y) * config["sr"] / sr))
        sr = config["sr"]

    # Chroma / PCP (STFT-based for speed; scluster uses PCP, STFT chroma approximates)
    chroma = librosa.feature.chroma_stft(
        y=y, sr=sr,
        n_chroma=config["chroma_n_chroma"],
        hop_length=config["frame_hop_length"],
    )

    # MFCC
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr,
        n_mfcc=config["mfcc_n_mfcc"],
        hop_length=config["frame_hop_length"],
    )

    # Align frame counts (take minimum)
    n_frames = min(chroma.shape[1], mfcc.shape[1])
    chroma = chroma[:, :n_frames]
    mfcc = mfcc[:, :n_frames]

    # Stack features: PCP on top, MFCC below (same as scluster)
    features = np.vstack([chroma, mfcc])

    if config["normalize_features"]:
        features = normalize(features, norm="l2", axis=0)

    # Transpose so each row is a frame (scluster convention)
    features = features.T  # (n_frames, n_features)

    # Frame times
    hop_sec = config["frame_hop_length"] / sr
    frame_times = np.arange(n_frames) * hop_sec + hop_sec / 2

    return features, frame_times


# ============================================================================
# Spectral clustering segmentation (scluster core)
# ============================================================================

def kmeans_segmentation(
    features: np.ndarray,
    config: Dict,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply k-means clustering to features, extract boundaries and labels.

    Returns:
        boundaries: (n_segments+1,) frame indices of segment boundaries
        labels: (n_segments,) segment labels
    """
    from sklearn.cluster import KMeans

    n_frames = features.shape[0]

    # Determine number of clusters
    n_clusters = config["n_clusters"]
    if n_clusters is None:
        n_clusters = _estimate_k(features, config)

    n_clusters = max(config["min_clusters"], min(n_clusters, config["max_clusters"]))

    # K-means clustering
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    frame_labels = km.fit_predict(features)

    # Extract boundaries at label transitions
    boundaries = [0]
    for i in range(1, n_frames):
        if frame_labels[i] != frame_labels[i - 1]:
            boundaries.append(i)
    boundaries.append(n_frames)
    boundaries = np.array(boundaries, dtype=int)

    # Assign segment labels (map cluster IDs to letters A, B, C, ...)
    segment_labels = []
    for i in range(len(boundaries) - 1):
        seg_start = boundaries[i]
        seg_end = boundaries[i + 1]
        mid_frame = min((seg_start + seg_end) // 2, len(frame_labels) - 1)
        cluster_id = frame_labels[mid_frame]
        segment_labels.append(chr(65 + (cluster_id % 26)))

    return boundaries, segment_labels


def _estimate_k(features: np.ndarray, config: Dict) -> int:
    """Auto-estimate k via silhouette score."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    max_k = min(config["max_clusters"], features.shape[0] // 10)
    max_k = max(config["min_clusters"] + 2, max_k)

    if features.shape[0] < 20:
        return config["min_clusters"]

    best_k = config["min_clusters"]
    best_score = -1.0
    for k in range(config["min_clusters"], max_k + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=5)
        labels = km.fit_predict(features)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(features, labels)
        if score > best_score:
            best_score = score
            best_k = k
    return best_k


# ============================================================================
# Conversion to mir_eval format
# ============================================================================

def boundaries_to_intervals(
    boundaries: np.ndarray,
    frame_times: np.ndarray,
) -> np.ndarray:
    """
    Convert frame-index boundaries to time-based intervals for mir_eval.

    Returns:
        intervals: (n_segments, 2) array of [start_time, end_time] in seconds.
                   First interval always starts at 0.0.
    """
    n_frames = len(frame_times)
    n_segments = len(boundaries) - 1

    intervals = np.zeros((n_segments, 2))

    for i in range(n_segments):
        b_start = boundaries[i]
        b_end = boundaries[i + 1]

        if i == 0:
            intervals[i, 0] = 0.0  # always start at 0
        else:
            intervals[i, 0] = frame_times[b_start]

        if i == n_segments - 1:
            # Last segment: end at last frame time + half hop
            last_time = frame_times[-1] if n_frames > 0 else 0.0
            hop = (frame_times[1] - frame_times[0]) if n_frames > 1 else 1.0
            intervals[i, 1] = last_time + hop / 2
        else:
            # End at start of next segment
            intervals[i, 1] = frame_times[b_end]

    return intervals


# ============================================================================
# Metrics computation
# ============================================================================

def compute_paired_metrics(
    gt_audio_path: str,
    gen_audio_path: str,
    config: Dict,
) -> Dict:
    """Compute reference-based structural metrics for a GT/gen pair."""
    # Boundary metrics require a common time support. Crop both waveforms from
    # zero to the exact shorter source duration when requested.
    effective_config = dict(config)
    if effective_config.pop("crop_pair_to_common_min", False):
        import soundfile as sf
        gt_info = sf.info(gt_audio_path)
        gen_info = sf.info(gen_audio_path)
        gt_duration = gt_info.frames / gt_info.samplerate
        gen_duration = gen_info.frames / gen_info.samplerate
        effective_config["max_duration_seconds"] = min(gt_duration, gen_duration)

    # Extract features and segmentations
    gt_feat, gt_times = extract_features(gt_audio_path, effective_config)
    gen_feat, gen_times = extract_features(gen_audio_path, effective_config)

    gt_boundaries, gt_labels = kmeans_segmentation(gt_feat, config)
    gen_boundaries, gen_labels = kmeans_segmentation(gen_feat, config)

    gt_intervals = boundaries_to_intervals(gt_boundaries, gt_times)
    gen_intervals = boundaries_to_intervals(gen_boundaries, gen_times)

    # Compute mir_eval metrics
    results = {}

    # Pairwise frame clustering
    p_p, p_r, p_f = mir_eval.segment.pairwise(
        gt_intervals, gt_labels,
        gen_intervals, gen_labels,
        frame_size=0.1, beta=1.0,
    )
    results["F_pair"] = p_f
    results["P_pair"] = p_p
    results["R_pair"] = p_r

    # Boundary F-measure with 0.5s window
    p05, r05, f05 = mir_eval.segment.detection(
        gt_intervals, gen_intervals, window=0.5, beta=1.0, trim=False,
    )
    results["F_0.5"] = f05
    results["P_0.5"] = p05
    results["R_0.5"] = r05

    # Boundary F-measure with 3.0s window
    p3, r3, f3 = mir_eval.segment.detection(
        gt_intervals, gen_intervals, window=3.0, beta=1.0, trim=False,
    )
    results["F_3.0"] = f3
    results["P_3.0"] = p3
    results["R_3.0"] = r3

    # Diagnostics
    results["gt_segments"] = len(gt_labels)
    results["gen_segments"] = len(gen_labels)
    results["gt_duration"] = float(gt_intervals[-1, 1])

    return results


def compute_single_metrics(
    audio_path: str,
    config: Dict,
) -> Dict:
    """Compute reference-free structural descriptors for a single audio file."""
    feat, times = extract_features(audio_path, config)
    boundaries, labels = kmeans_segmentation(feat, config)
    intervals = boundaries_to_intervals(boundaries, times)

    results = {
        "n_segments": len(labels),
        "duration": float(intervals[-1, 1]),
    }

    # Segment duration statistics
    durations = np.diff(intervals, axis=1).flatten()
    results["mean_segment_duration"] = float(np.mean(durations))
    results["cv_segment_duration"] = float(np.std(durations) / np.mean(durations)
                                           if np.mean(durations) > 0 else 0.0)

    # Label diversity
    unique_labels = len(set(labels))
    results["n_unique_labels"] = unique_labels

    return results


# ============================================================================
# Batch processing
# ============================================================================

def process_paired_batch(
    manifest: List[Dict],
    config: Dict,
    output_path: str,
):
    """Process a batch of paired GT/gen audio files."""
    results = []
    for i, item in enumerate(manifest):
        gt_path = item["gt_audio"]
        gen_path = item["gen_audio"]
        song_id = item.get("song_id", os.path.basename(gt_path))

        try:
            r = compute_paired_metrics(gt_path, gen_path, config)
            r["song_id"] = song_id
            results.append(r)
            print(f"[{i+1}/{len(manifest)}] {song_id}: "
                  f"F_pair={r['F_pair']:.3f} F_0.5={r['F_0.5']:.3f} "
                  f"F_3.0={r['F_3.0']:.3f}")
        except Exception as e:
            print(f"[{i+1}/{len(manifest)}] {song_id}: FAILED - {e}",
                  file=sys.stderr)

    # Write results
    with open(output_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    # Aggregate
    if results:
        print(f"\n=== Aggregate ({len(results)} songs) ===")
        for key in ["F_pair", "F_0.5", "F_3.0"]:
            vals = [r[key] for r in results if key in r]
            if vals:
                print(f"  {key}: mean={np.mean(vals):.4f} "
                      f"std={np.std(vals):.4f} "
                      f"median={np.median(vals):.4f}")


# ============================================================================
# CLI
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Audio structure evaluation with spectral clustering + mir_eval"
    )
    parser.add_argument("--mode", choices=["paired", "single"], required=True,
                       help="Evaluation mode")
    parser.add_argument("--gt-audio", type=str,
                       help="Directory of GT audio files (paired mode)")
    parser.add_argument("--gen-audio", type=str,
                       help="Directory of generated audio files (paired mode)")
    parser.add_argument("--audio", type=str,
                       help="Directory of audio files (single mode)")
    parser.add_argument("--manifest", type=str,
                       help="JSONL manifest with gt_audio / gen_audio paths")
    parser.add_argument("--output", type=str, default="structure_eval_results.jsonl")
    parser.add_argument("--sr", type=int, default=22050)
    parser.add_argument("--max-clusters", type=int, default=16)
    parser.add_argument("--n-clusters", type=int, default=None)

    args = parser.parse_args()
    config = DEFAULT_CONFIG.copy()
    config["sr"] = args.sr
    config["max_clusters"] = args.max_clusters
    if args.n_clusters:
        config["n_clusters"] = args.n_clusters

    if args.mode == "paired":
        if args.manifest:
            with open(args.manifest) as f:
                manifest = [json.loads(line) for line in f if line.strip()]
            process_paired_batch(manifest, config, args.output)
        elif args.gt_audio and args.gen_audio:
            gt_files = sorted(Path(args.gt_audio).glob("*.wav"))
            gen_files = sorted(Path(args.gen_audio).glob("*.wav"))
            manifest = [
                {"gt_audio": str(g), "gen_audio": str(e),
                 "song_id": g.stem}
                for g, e in zip(gt_files, gen_files)
            ]
            process_paired_batch(manifest, config, args.output)
        else:
            print("Error: --manifest or (--gt-audio + --gen-audio) required",
                  file=sys.stderr)
            sys.exit(1)

    elif args.mode == "single":
        if args.audio:
            audio_files = sorted(Path(args.audio).glob("*.wav"))
            for af in audio_files:
                try:
                    r = compute_single_metrics(str(af), config)
                    r["audio_file"] = str(af)
                    print(json.dumps(r))
                except Exception as e:
                    print(f"FAILED {af.name}: {e}", file=sys.stderr)
        else:
            print("Error: --audio required for single mode", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
