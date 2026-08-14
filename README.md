# MusicLayout

This repository is the official code release for **MusicLayout: Explicit
Structural Planning for Controllable Text-to-Music Generation**. It contains
only the paper's converged MusicLayout path. Exploratory experiments, tests,
API servers, cluster launch wrappers, and unrelated
evaluation utilities are intentionally excluded.

## Paper

[MusicLayout: Explicit Structural Planning for Controllable Text-to-Music
Generation](https://arxiv.org/abs/2608.09035) is available on arXiv.

## Citation

If you find MusicLayout useful, please cite:

```bibtex
@misc{li2026musiclayout,
  title         = {MusicLayout: Explicit Structural Planning for Controllable Text-to-Music Generation},
  author        = {Li, Shuyu and Zhang, Kejun and Lei, Jiahe and Ji, Shulei and Wang, Zihao and Yu, Jiaxing and Wu, Wanying and Wang, Lei},
  year          = {2026},
  eprint        = {2608.09035},
  archivePrefix = {arXiv},
  primaryClass  = {cs.SD},
  url           = {https://arxiv.org/abs/2608.09035}
}
```

## What is included

- `musiclayout/schema.py`: MusicLayout serialization, parsing, and validation.
- `scripts/extract_layouts.py`: MIDI/audio to structural annotation pipeline.
- `musiclayout/extract_audio_codes.py`: ACE-Step 5 Hz token extraction.
- `musiclayout/prepare_training_data.py`: aligned
  prompt--layout--audio training records.
- `musiclayout/{layout_lm,dataset,format_chat,trainer,run_training}.py`:
  the two-stage LM adaptation used in the paper.
- `musiclayout/run_inference.py`: automatic plan-to-audio generation and
  reference/edited-layout conditioning.
- `scripts/data/`: MIDI rendering and dataset filtering utilities.
- `scripts/metrics/`: the complete paper metric pipeline: normalization,
  paired-audio preparation, FAD, SSIM, PaSST-KL, CLAPScore, SCM Energy
  Distance, and acoustic-boundary F-scores.
- `configs/train_9_1_6gpu.yaml`: the paper-scale six-GPU, 9:1
  train/development recipe.
- `configs/inference_paper.yaml`: the paper inference and retry protocol.

No checkpoints, datasets, generated audio, or third-party ACE-Step source are
bundled. Obtain those assets separately and follow their applicable terms.

## Paper-to-code annotations

Every source module implementing the proposed method begins with a
``Paper correspondence`` comment. These comments identify the relevant paper
section and state the exact implementation role: MusicLayout representation
extraction and validation, the unified ``c, l, a`` training/inference sequence, or the
evaluation protocol. Comments beside non-obvious steps further identify the
repetition/variation calculation, sequence loss masking, inference constraints,
and audio normalization/SCM calculations. This mapping is intended to make the
released source directly reviewable against the paper rather than requiring
readers to infer the connection from filenames.

## Environment

Linux, Python 3.11 or 3.12, and CUDA-capable PyTorch are required. This matches
the Python range declared by the pinned ACE-Step 1.5 revision. The experiments
reported in the paper used six 80 GB NVIDIA A800 GPUs, but the code and
configuration do not require that GPU model. Other GPU models and smaller GPU
counts can be used by adjusting
`torchrun --nproc_per_node`, per-rank batch size, and gradient accumulation
while preserving an effective batch size of 48.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e '.[metrics]'
```

Install [ACE-Step 1.5](https://github.com/ace-step/ACE-Step-1.5) separately at
`third_party/ACE-Step-1.5` and follow its official environment instructions for
the audio tokenizer and DiT renderer. The reported experiments used upstream
commit `97ac5116c103c05532e4968a83b9046181248da6`:

```bash
git clone https://github.com/ace-step/ACE-Step-1.5.git third_party/ACE-Step-1.5
git -C third_party/ACE-Step-1.5 checkout 97ac5116c103c05532e4968a83b9046181248da6
```

The expected base LM is:

```text
third_party/ACE-Step-1.5/checkpoints/acestep-5Hz-lm-1.7B
```

`requirements.txt` records direct Python dependencies. Exact CUDA/PyTorch
builds should be selected for the target machine; the upstream ACE-Step
environment supplies renderer-specific dependencies.

MIDI-to-WAV rendering additionally requires the system FluidSynth library and
a legally obtained SoundFont. Pass the SoundFont path with `--soundfont`; the
example below uses `assets/MuseScore_General.sf2`, which is not bundled in this
repository.

The repository intentionally does not include unit tests, smoke-test fixtures,
cluster-specific launch scripts, or generated artifacts. These are not needed
to describe or run the released paper pipeline.

## Data contract

Each source item needs a MIDI file and its aligned rendered WAV. The paper uses
FreeMIDI for training. Captions were produced with MOSS-Music from the MIDI,
audio, and extracted layout; because that external model is not redistributed,
community reproductions may provide an equivalent caption JSONL.

The MusicLayout contains integer-second segment spans, section labels, material
families, repetition/variation, texture/change descriptors, and instrument
tuples in `instrument:register:density:energy` form. Segment-level energy,
density, and instrument-function fields are not part of the representation.

## Reproduction pipeline

Run commands from this directory.

1. Render MIDI to WAV when aligned audio is not already available, then filter
   the source corpus using the paper duration/instrument-count criteria:

   ```bash
   python scripts/data/render_midi_to_wav.py \
     --midi-dir data/raw/midi \
     --output-dir data/raw/wav \
     --soundfont assets/MuseScore_General.sf2

   python scripts/data/filter_freemidi.py \
     --midi-dir data/raw/midi \
     --kept-manifest data/freemidi_selection.jsonl
   ```

2. Extract MusicLayout source records and the audio-pair manifest:

   ```bash
   python scripts/extract_layouts.py \
     --midi-dir data/raw/midi \
     --wav-dir data/raw/wav \
     --selection-manifest data/freemidi_selection.jsonl \
     --output-root data/layout_source
   ```

3. Merge the external captions into
   `data/layout_source/layout_jsonl/songs.jsonl`. Preserve the `id`, `segments`,
   and `duration_sec` fields, put the detailed caption in `caption_overall`, and
   write the result to
   `data/layout_source/layout_jsonl/songs_captioned.jsonl`.

4. Extract 5 Hz ACE-Step audio codes:

   ```bash
   python -m musiclayout.extract_audio_codes \
     --manifest data/layout_source/pairs_manifest.jsonl \
     --output-dir data/audio_codes_5hz \
     --acestep-root third_party/ACE-Step-1.5 \
     --device cuda
   ```

5. Build MusicLayout training records. Splitting is deliberately deferred until
   after length filtering so the final artifact has an exact 9:1 ratio:

   ```bash
   python -m musiclayout.prepare_training_data \
     --songs-jsonl data/layout_source/layout_jsonl/songs_captioned.jsonl \
     --profile-source-jsonl data/layout_source/layout_jsonl/songs.jsonl \
     --caption-source-jsonl data/layout_source/layout_jsonl/songs_captioned.jsonl \
     --require-caption-source-match \
     --codes-dir data/audio_codes_5hz \
     --output data/acestep_training_full.jsonl \
     --dev-ratio 0 --test-ratio 0 \
     --min-duration-sec 15 \
     --drop-zero-audio-label-rows \
     --audio-label-filter-tokenizer third_party/ACE-Step-1.5/checkpoints/acestep-5Hz-lm-1.7B \
     --audio-label-filter-max-seq-len 4096
   ```

6. Remove Stage-1 targets exceeding the context length, then create the
   deterministic 9:1 train/development split (`round(N * 0.1)` development
   rows). No test partition is created:

   ```bash
   python scripts/filter_overlength_plans.py \
     --input data/acestep_training_full.jsonl \
     --output data/acestep_training_stage1safe_unsplit.jsonl \
     --tokenizer third_party/ACE-Step-1.5/checkpoints/acestep-5Hz-lm-1.7B \
     --max-seq-len 4096

   python scripts/create_9_1_split.py \
     --input data/acestep_training_stage1safe_unsplit.jsonl \
     --output data/acestep_training_9_1_stage1safe.jsonl \
     --seed 20260501
   ```

7. Train. Stage 1 learns the MusicLayout plan tokens; Stage 2 alternates plan and
   ground-truth-layout-to-audio tasks. Model/optimizer parameters remain FP32
   and FSDP computation uses BF16.

   ```bash
   torchrun --nproc_per_node=6 -m musiclayout.run_training \
     --config configs/train_9_1_6gpu.yaml \
     --device cuda --fsdp on
   ```

   Select the Stage-2 checkpoint with minimum development `layout2audio` loss.
   The trainer names it
   `stage2_best_dev_layout2audio_epochN`, where `N` is the selected epoch.

8. Generate with the selected checkpoint:

   ```bash
   export MUSICLAYOUT_CHECKPOINT=checkpoints/musiclayout/stage2_best_dev_layout2audio_epochN

   python -m musiclayout.run_inference \
     --config configs/inference_paper.yaml \
     --caption "An energetic instrumental rock track with evolving sections." \
     --mode full \
     --acestep-root third_party/ACE-Step-1.5 \
     --device cuda \
     --output outputs/example.wav
   ```

   `configs/inference_paper.yaml` supplies the reported duration, sampling,
   retry, renderer, and seed settings. Explicit CLI options override the
   corresponding configuration values. In `full` mode, `--output` must name a
   `.wav` file; the renderer writes that exact path.

Generated MusicLayouts are schema-validated before audio-token generation. The
default inference path constrains only the outer `<think>`/`<layout>` boundary;
it does not rewrite the model-generated CoT or layout. For controlled
generation, pass a saved plan bundle to the inference CLI and edit only its
MusicLayout text before continuing audio-token generation.

The paper duration protocol is `--duration-source layout`, which is also the
default. After MusicLayout validation, inference parses the last `<seg>` and
uses its `time=start-end` endpoint as the target duration. At 5 Hz, a layout ending at
150 seconds therefore produces exactly 750 audio-code tokens, and the same
150-second value is passed to the DiT renderer. `--duration-source cot` instead
uses the generated CoT `duration:` field. `--duration-source explicit` requires
`--duration SECONDS`. An explicit duration may also be supplied as a plan
generation hint with the other modes, but it never rewrites model-generated
CoT or layout content.

## Paper metrics

Install FFmpeg/FFprobe in addition to the Python metric dependencies. Arrange
each system directory with filenames identical to its reference directory.

First normalize every source non-destructively to mono 44.1 kHz PCM16,
`-14 LUFS`, and a `-1 dBTP` ceiling:

```bash
python scripts/metrics/normalize_audio.py \
  --source reference=data/reference \
  --source musiclayout=outputs/musiclayout \
  --output-root evaluation/normalized \
  --sample-rate 44100 --bit-depth 16 \
  --target-lufs -14 --true-peak-dbtp -1
```

FAD and CLAPScore use complete normalized clips. PaSST-KL, SSIM, and boundary
agreement use filename-matched clips cropped from time zero to their exact
common-minimum duration:

```bash
python scripts/metrics/prepare_paired_audio.py \
  --generated-dir evaluation/normalized/musiclayout \
  --reference-dir evaluation/normalized/reference \
  --output-root evaluation/paired

python scripts/metrics/compute_fad_ssim.py \
  --generated-dir evaluation/normalized/musiclayout \
  --reference-dir evaluation/normalized/reference \
  --metrics fad --device cuda:0 \
  --vggish-repo third_party/torchvggish \
  --output evaluation/fad.json

python scripts/metrics/compute_fad_ssim.py \
  --generated-dir evaluation/paired/generated \
  --reference-dir evaluation/paired/reference \
  --metrics ssim --sampling-rate 32000 --device cuda:0 \
  --output evaluation/ssim.json

python scripts/metrics/compute_passt_kl.py \
  --generated-dir evaluation/paired/generated \
  --reference-dir evaluation/paired/reference \
  --device cuda:0 --output evaluation/passt_kl.json

python scripts/metrics/compute_clap_score.py \
  --manifest evaluation/clap_manifest.jsonl \
  --audio-field audio_path --text-field caption \
  --window-seconds 10 --hop-seconds 10 \
  --output evaluation/clap.jsonl
```

The CLAP manifest contains one JSON object per line with `audio_path` and
`caption`. The implementation zero-pads only the last partial 10-second window
and averages window scores per clip.

For SCM, arrange WAV files as
`evaluation/scm_sources/{freemidi,midicaps,muchin}/{reference,system_name}/*.wav`.
All systems within a dataset must share the same filenames. The first command
computes the 26 hierarchy descriptors; the second jointly standardizes GT and
systems within each dataset and reports SCM Energy Distance:

```bash
python scripts/metrics/compute_scm.py \
  --source-root evaluation/scm_sources --seed 20260721 \
  --output-dir evaluation/scm --all-items --workers 16

python scripts/metrics/compute_scm_energy.py \
  --input-dir evaluation/scm --all-systems --seed 20260721 \
  --output evaluation/scm_energy.csv
```

For a single generated/reference pair, acoustic boundary agreement is:

```bash
python scripts/metrics/audio_boundary.py \
  --mode paired \
  --gt-audio evaluation/paired/reference/example.wav \
  --gen-audio evaluation/paired/generated/example.wav \
  --output evaluation/boundary.jsonl
```

`audio_boundary.py` reports the paper's 0.5-second and 3-second tolerance
F-scores. `compute_boundary_fscore.py` provides the same calculation for the
paper-scale multi-system manifest layout.

## Reproducibility notes

### Fixed random seeds

Use the following fixed seeds for the reported protocol. They are set
explicitly in the released commands/configuration rather than relying on a
library default.

| Component | Seed | Use |
| --- | ---: | --- |
| 9:1 train/development split | `20260501` | `create_9_1_split.py --seed 20260501` |
| Training and data-loader shuffling | `42` | `training.seed` in `train_9_1_6gpu.yaml` |
| Stochastic MusicLayout inference and DiT rendering | `8602` | `randomness.base_seed` in `inference_paper.yaml`; the same effective seed is passed explicitly to the ACE-Step renderer; record any per-item/retry seed when generating additional samples |
| SCM item sampling, Louvain hierarchy, and sliced-Wasserstein diagnostic | `20260721` | `compute_scm.py` and `compute_scm_energy.py --seed 20260721` |
| Acoustic-boundary K-means | `42` | fixed internally by `audio_boundary.py` |

The inference JSON sidecar records the effective seed when `--output-json` is
used. Fixed seeds make the released Python/PyTorch calls repeatable; exact
bitwise equality can still depend on the CUDA, PyTorch, and third-party
ACE-Step renderer versions recorded for the run.

- Context length: 4,096 tokens.
- Dataset split: deterministic 90% train / 10% development; no training-corpus
  test split.
- Effective batch size: 48 (`6 GPUs × batch 2 × accumulation 4`).
- Stage 1: plan only, 10 epochs, learning rate `1e-4`.
- Stage 2: plan + layout-to-audio, learning rate `3e-5`, early stopping on
  development layout-to-audio loss.
- Inference: layout temperature/top-p `0.8/0.95`; audio-code temperature/top-p
  `0.9/0.95`.
- The audio tokenizer and DiT renderer remain frozen.

Record dataset hashes, the exact ACE-Step commit, CUDA/PyTorch versions, GPU
count, and any seed values that intentionally differ from the fixed protocol.

## License

Copyright 2026 Shuyu Li.

Original MusicLayout code and documentation in this repository are released
under the [Apache License 2.0](LICENSE). Third-party software, datasets, model
weights, generated media, and other assets remain subject to their respective
licenses and terms. In particular, installing or using ACE-Step 1.5 requires
acceptance of its own license and does not make it part of this repository's
Apache-2.0-licensed work.
