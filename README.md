# MambaSeg: Conditional Diffusion-Guided Visual State Space Model

PyTorch code accompanying **Conditional Diffusion-Guided Visual State Space Model for Semantic Segmentation of Optical Remote Sensing Images**.

[Overview](#overview) | [Demo](#interactive-demo) | [Method](#method) | [Installation](#installation) | [Data Preparation](#data-preparation) | [Training](#training) | [Evaluation](#evaluation) | [Inference](#inference) | [Repository Structure](#repository-structure) | [Validation](#validation) | [Citation](#citation) | [License](#license)

## Overview

MambaSeg combines an Edge-Guided Mamba (EGMamba) encoder and decoder, Difference-Aware Feature Fusion (DiffFusion), Frequency Feature Enhancement (FreEnhance) and image-conditioned reverse diffusion for optical remote sensing semantic segmentation. This package includes training, checkpoint resumption, original-size evaluation, overlapping tiled inference, ISPRS/LoveDA label readers, and an offline interactive demo.

## Interactive demo

Run an example without downloading data or pretrained weights:

```bash
python -m pip install -r requirements.txt
python demo.py
```

Open `artifacts/demo/MambaSeg_Demo.html`. Select a reverse diffusion step, play the denoising sequence, switch between class overlay/class map/confidence, adjust opacity, toggle the reference and download a PNG. The viewer embeds actual float32 predictions from every sampling step and works offline.

![MambaSeg procedural segmentation demo](docs/demo_preview.png)

A prepared [offline demo](demo.html) is included. Download the HTML file and open it locally; GitHub's file viewer displays its source. The compact complete model is trained on eight procedural aerial-like scenes and tested on a separate procedural seed. This is a software demonstration, not Potsdam, Vaihingen or LoveDA validation. See [DEMO.md](DEMO.md).

## Method

| Component | Purpose | Code |
| --- | --- | --- |
| EGMamba | Spatial attention, Sobel edge guidance, gated four-direction selective state recurrence | [modules.py](mambaseg/modules.py), [scan.py](mambaseg/scan.py) |
| Conditional encoder | Four feature scales at strides 4, 8, 16 and 32 | [model.py](mambaseg/model.py) |
| DiffFusion | Shared channel/spatial attention, local absolute differences and adaptive fusion gates | [modules.py](mambaseg/modules.py) |
| FreEnhance | Radial FFT separation and bidirectional cross-frequency token attention | [modules.py](mambaseg/modules.py) |
| Conditional diffusion | Noised semantic fields, time-conditioned denoising and iterative reconstruction | [diffusion.py](mambaseg/diffusion.py) |
| Joint supervision | 0.5 noise MSE + 0.5 semantic cross entropy | [diffusion.py](mambaseg/diffusion.py) |

The state scan has a CPU-compatible PyTorch implementation and an optional upstream `mamba-ssm` CUDA backend. It implements a selective state recurrence rather than substituting convolutions for the scan. Frequency attention keeps all spectral tokens and chunks queries to limit attention workspace.

## GPU training and validation

See [GPU.md](GPU.md) for CUDA wheel installation, device diagnostics, dataset requirements, smaller-batch starting profiles, training/validation commands and memory troubleshooting. The shared entry points are `python gpu.py doctor`, `python gpu.py train ...` and `python gpu.py validate ...`. This GPU update was statically reviewed; no local model training or GPU execution was performed.

## Installation

Use Python 3.10+ and a matching PyTorch build. For CPU:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

CUDA users should install an appropriate PyTorch build first. The default `backend: "torch"` needs no compiled extensions. For larger training jobs, optionally install a compatible `mamba-ssm` build and set `model.backend` to `"cuda"`. See [THIRD_PARTY.md](THIRD_PARTY.md). The accelerated backend and GPU memory requirements have not been validated locally. Dense frequency attention and unrolled diffusion remain expensive even with accelerated scanning.

## Data Preparation

Manifests are nonempty JSON lists, with paths relative to the manifest file:

```json
[
  {"image":"../images/scene01.tif","mask":"../labels/scene01.png","group":"scene01"}
]
```

Each entry needs a source-scene `group`. Split original scenes before producing patches. All patches from one source image must retain the same group. Training rejects shared image paths, mask paths or scene groups across train, validation and optional test manifests.

Images may be HWC PNG/JPEG/TIFF/NumPy arrays. `data.channels` selects the band order, and `data.image_scale` maps values to `[0,1]`. Out-of-range values raise an error. There is no implicit RGB conversion of multispectral TIFFs.

### ISPRS Potsdam / Vaihingen

Use `label_mode: "isprs"` for exact RGB labels. Unknown colors raise an error.

| Class ID | Class | RGB color |
| --- | --- | --- |
| 0 | Impervious surfaces | 255,255,255 |
| 1 | Buildings | 0,0,255 |
| 2 | Low vegetation | 0,255,255 |
| 3 | Trees | 0,255,0 |
| 4 | Cars | 255,255,0 |
| 5 | Clutter/background | 255,0,0 |

For Potsdam RGBIR TIFFs, `channels: [3,0,1]` selects NIR, red and green as described in the paper. If your TIFF is already IRRG, use `[0,1,2]`. Vaihingen's example assumes an IRRG image. Check the actual file band order. The default scale is 255; change it for other radiometric ranges.

Build manifests from folders whose image and label stems match:

```bash
python prepare_data.py manifest --images data/potsdam/train_images --masks data/potsdam/train_labels --image-glob "**/*.tif" --mask-extension .tif --output data/potsdam/train_all.json
python prepare_data.py split --manifest data/potsdam/train_all.json --output data/potsdam/manifests
python prepare_data.py manifest --images data/potsdam/test_images --masks data/potsdam/test_labels --image-glob "**/*.tif" --mask-extension .tif --output data/potsdam/manifests/test.json
```

Adapt `--mask-suffix`, `--mask-extension` and input folders to your layout. For already cropped files, use `--group-regex` with a capture group identifying the original scene. The generic adapter expects matched stems; standard ISPRS image/label names may need a prepared mapping or renamed copies. It never renames source files. Set `data.test` in the config if you want training-time checks against your held-out test manifest.

The paper describes 14/24 Potsdam and 17/16 Vaihingen train/test image counts, but supplies no scene identifiers or validation split. Supply your verified split; these examples do not invent the original scene IDs. Validation must be reserved from training scenes. Configurations request 140 and 24 random crops per training scene per epoch, respectively; crops are drawn anew each epoch.

### LoveDA

The adapter reads `Train/{Urban,Rural}/{images_png,masks_png}` and the corresponding `Val/` folders:

```bash
python prepare_data.py loveda --root data/LoveDA --output data/loveda/manifests
```

The `loveda` label reader maps raw ID 0 to ignore 255, and raw IDs 1..7 to training IDs 0..6: background, building, road, water, barren, forest, agriculture. Class 0 after mapping is valid background. The unlabeled official test set is not used to compute metrics. The included configuration selects RGB channels `[0,1,2]`.

### Custom data and a synthetic workflow

For custom single-channel masks, select `label_mode: "indexed"`, use IDs `0..K-1`, and reserve 255 for ignored pixels. Choose `num_classes` consistently in model and data configuration.

```bash
python prepare_data.py synthetic --output data/synthetic
python run.py train --config configs/synthetic.json --output runs/synthetic --device cpu
python run.py evaluate --checkpoint runs/synthetic/best.pt --manifest data/synthetic/manifests/test.json --output runs/synthetic/test.json --size 48 --steps 8 --device cpu
```

This short workflow verifies data and checkpoint plumbing. Three epochs are not a convergence claim. `demo.py` performs a longer standalone synthetic fit for the prepared viewer.

## Training

```bash
python run.py train --config configs/potsdam.json --output runs/potsdam --device cuda
python run.py train --config configs/vaihingen.json --output runs/vaihingen --device cuda
python run.py train --config configs/loveda.json --output runs/loveda --device cuda
```

The dataset presets use Adam, learning rate `1e-4`, weight decay `5e-3`, cosine annealing, 300 epochs, batch size 8, 512x512 crops, and equal MSE/CE weights. Configuration paths for manifests resolve relative to the configuration file. Flip/rotation augmentation acts identically on images and labels; padding labels is ignored in the loss.

`training_mode: "unroll"` follows Algorithm 1's reverse loop from a sampled training step to zero. MSE supervises every visited noise state and CE supervises the final reconstructed field. This is costly. `"single"` uses one sampled timestep as in Eq. (42) and computes CE on that step's clean estimate. The demo uses this latter option. Both modes are implemented and tested; they are different optimization procedures.

Training uses 20 noise levels. Inference can use 50 or another positive number of reverse steps on the same cumulative-alpha curve, with normalized time conditioning. This prevents out-of-range timestep embeddings. Linear beta endpoints, semantic encoding and reverse sampler are explicit choices in [IMPLEMENTATION.md](IMPLEMENTATION.md).

Resume at an epoch boundary with the same configuration:

```bash
python run.py train --config configs/potsdam.json --output runs/potsdam --resume runs/potsdam/last.pt --device cuda
```

Checkpoints store the model, optimizer, scheduler, epoch, best validation mIoU, resolved configuration, history and Python/NumPy/PyTorch RNG state. `best.pt` is selected using validation mIoU. Data loading uses zero worker processes to restore crop/augmentation RNG at epoch boundaries. Exact GPU reproducibility across hardware/software is not established. Only load trusted checkpoint files.

## Evaluation

```bash
python run.py evaluate --checkpoint runs/potsdam/best.pt --manifest data/potsdam/manifests/test.json --output runs/potsdam/test.json --device cuda
```

Default evaluation resizes the condition image to 512x512, runs conditional reverse diffusion, resizes class probabilities to the original dimensions and compares with the original labels. OA, mean F1 and mean IoU come from one dataset-level confusion matrix. Classes absent from both targets and predictions are excluded from macro means and reported as `null`. ISPRS clutter is included by default. No boundary erosion or hidden class exclusion is applied.

For native-resolution overlapping patches:

```bash
python run.py evaluate --checkpoint runs/potsdam/best.pt --manifest data/potsdam/manifests/test.json --output runs/potsdam/test_tiled.json --mode tile --size 512 --overlap 128 --device cuda
```

Tiled evaluation blends probabilities with positive Hann weights. It is a separate protocol from resized evaluation; record the mode, step count, sampling seed, class policy and band order alongside scores.

## Inference

```bash
python run.py predict --checkpoint runs/potsdam/best.pt --image data/example.tif --output artifacts/prediction --device cuda
python run.py predict --checkpoint runs/potsdam/best.pt --image data/example.tif --output artifacts/tiled --mode tile --size 512 --overlap 128 --device cuda
```

Outputs include an integer class mask, color map, overlay and float32 class probabilities. To run a checkpoint saved with the CUDA scan on CPU, add `--backend torch --device cpu`. The display overlay uses the three selected input bands; NIR composites should not be described as natural RGB imagery.

## Repository Structure

```text
configs/                   Dataset presets and a compact synthetic configuration
mambaseg/                  Model, diffusion, data, metrics and inference
tests/                     Numerical and end-to-end CPU checks
docs/                      Prepared demo preview and measured validation artifacts
.github/workflows/         CPU test workflow
run.py                     Training, evaluation and prediction CLI
prepare_data.py            Manifest adapters, group splits and synthetic examples
profile_model.py           Parameter count and single-denoiser forward check
demo.py / demo.html         Demo generator and prepared offline viewer
IMPLEMENTATION.md          Paper-to-code mapping and explicit choices
```

## Validation

Run `python -m pytest -q`. Tests cover recurrence values and gradients against a sequential oracle, four-direction merge alignment, frequency mask/Hermitian correctness, diffusion oracle transitions, both training modes, ignored labels, deterministic seeded sampling, label/band mappings, leakage checks, confusion metrics, checkpoint resumption and tiled inference. [VALIDATION.md](VALIDATION.md) records actual local checks and limits.

```bash
python profile_model.py --config configs/potsdam.json --output artifacts/model_profile.json
```

The configurable architecture is not calibrated to reproduce the paper's reported 75.44M-parameter R18-VMamba-T variant. The article does not provide a complete construction of that variant. See the measured profile and [IMPLEMENTATION.md](IMPLEMENTATION.md).

## Citation

```bibtex
@article{wang2026mambaseg,
  author = {Wang, Zhen and Yuan, Shen Ao and Li, Ruixiang and Li, Jiayuan and Wang, Xiaotian and Xu, Nan},
  title = {Conditional Diffusion-Guided Visual State Space Model for Semantic Segmentation of Optical Remote Sensing Images},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  volume = {19},
  pages = {6253--6273},
  year = {2026},
  doi = {10.1109/JSTARS.2026.3655402}
}
```

See [CITATION.bib](CITATION.bib) and [CITATION.cff](CITATION.cff). Metadata is transcribed from the supplied article.

## License

No software license has been assigned to this package. The paper's CC BY 4.0 notice does not by itself assign a license to newly written software. Dependency licenses remain with their respective projects; see [THIRD_PARTY.md](THIRD_PARTY.md).
