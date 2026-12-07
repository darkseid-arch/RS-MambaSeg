# Validation record

Local checks were performed on 2026-12-07 with Python 3.12.16, PyTorch 2.5.1+cpu and CPU execution. No CUDA device was available. The GitHub workflow is included but has not run for this new package.

## Automated numerical and workflow tests

`python -m pytest -q`: **13 passed** (18.54 seconds in the recorded run).

The suite checks:

- Affine-prefix scan outputs and gradients against a sequential recurrence across chunk boundaries.
- Exact alignment of all four traversals on rectangular feature maps.
- Exhaustive/disjoint radial frequency masks, Hermitian projection and real inverse transforms.
- Finite input and parameter gradients through cross-frequency attention.
- Forward corruption and DDIM transitions against known clean/noise oracle values.
- Finite backward passes for both single-step and unrolled training, including ignored pixels.
- Identical seeded sampling, probability normalization, full trajectory and odd input dimensions.
- LoveDA ignore/class conversion, ISPRS color decoding, multispectral band order and scale validation.
- Scene/path leakage rejection and dataset-level confusion metrics.
- Two-epoch training, best/last checkpoints, epoch-boundary resumption with exactly matching model tensors and losses, held-out evaluation and overlapping tiled prediction.

An additional compact-model check executed all **20** reverse training steps, then backpropagated the joint loss. All model parameter gradients were present and finite. This validates execution, not training convergence. The recorded initial random-label joint loss was 251.8041.

## Dataset-preset model

The Potsdam configuration has **41,555,800 trainable parameters**. One CPU denoising call on a `[1,3,512,512]` image and `[1,6,512,512]` noisy semantic field produced a finite `[1,6,512,512]` output. Its observed elapsed time was 26.46 seconds. This is a single call, not a 50-step segmentation latency or a hardware-independent benchmark.

[docs/model_profile.json](docs/model_profile.json) records exact shapes, parameters, schedule endpoint and configuration. This architecture is not the incompletely specified 75.44M-parameter variant described in the article.

## Procedural demonstration

The complete compact model has **77,229 parameters**. The prepared demo used 300 updates on eight 48x48 procedural scenes and eight reverse diffusion steps on a separate scene (seed 901). No real remote sensing dataset or pretrained weights were used.

For a fixed training batch, timestep 10 and fixed noise seed 91, joint loss changed from **0.799475** to **0.269140**. This diagnostic holds the noise and timestep constant; it does not use the held-out scene for optimization. Random-time noise loss values vary strongly with timestep and their first/last values are not convergence evidence.

The separate procedural scene produced OA **0.845920**, mean IoU **0.589428** and mean F1 **0.663896**. These are synthetic demonstration numbers only. In particular, the road class remains weak (IoU about 0.0187); the demo is not presented as uniformly successful across classes. Exact confusion counts, settings and all first/last sampled loss values are in [docs/demo_summary.json](docs/demo_summary.json).

The `run.py predict` CLI loaded the generated checkpoint and reproduced the demo's float32 probability array exactly (maximum absolute difference 0.0) with identical size, steps and seed. Synthetic manifest generation also executed successfully.

## Offline viewer checks

The prepared preview PNG was visually inspected. A Node VM with DOM/canvas mocks executed the actual embedded JavaScript and checked all eight steps, finite normalized probabilities, zero-opacity equality to source pixels, grayscale confidence, reference visibility, play/pause, download-handler invocation and embedded-only assets. This is a script/control check, not a real browser rendering or PNG encoder test. The in-app browser preview could not complete because its tab was not attached to the active browser session.

## Remaining validation

Real-data experiments, original train/test scene lists, original benchmark weights, original paper metrics, 75.44M parameter matching, full 300-epoch training, GPU memory/runtime, CUDA-kernel parity and browser-specific rendering have not been validated. The included CI configuration targets Python 3.10/3.12, but only the local Python 3.12 environment has executed the suite so far. No benchmark result or CI success is inferred from a synthetic test.
