# Offline MambaSeg demonstration

Open the root `demo.html` after downloading it. It embeds input pixels, the synthetic reference and float32 class probabilities from all eight reverse diffusion steps. It requires no server, CDN, account or network connection.

Controls select a reverse step, play the sequence, show an overlay/class map/confidence image, adjust opacity, hide/show the reference and export the current canvas as PNG. The browser visualizes embedded outputs; it does not run PyTorch or train a model.

## Regenerate

```bash
python -m pip install -r requirements.txt
python demo.py --output artifacts/demo --updates 300 --size 48 --sample-steps 8
```

Outputs include the HTML viewer, input/reference images, predicted class/color/overlay images, class probabilities, a preview, `summary.json` and a compact checkpoint. The root demo is a prepared output from this command. The runtime checkpoint stays in `artifacts/` and is excluded from the release archive.

## Demonstration settings

The complete four-scale model retains EGMamba, all four state directions, DiffFusion, FreEnhance, time conditioning and iterative reverse sampling. To run on CPU, it uses widths `(8,12,16,24)`, one block per stage, state dimension 2 and expansion 1. This gives a compact architecture rather than the dataset preset widths.

Eight procedural 48x48 aerial-like scenes use seeds 21..28. The held-out scene uses seed 901. Classes are vegetation, building, road and water. Training uses 300 Adam updates at learning rate 0.002, batch size 2, seed 24 and the single-timestep joint objective. It retains the 20-level forward noise schedule and uses eight reverse sampling steps with initial-noise seed 17. Dataset presets use different architecture sizes, optimization settings, 50 inference steps and unrolled training.

The viewer includes intermediate semantic probabilities from the evolving reverse state. Such intermediate states can be noisy and are not final calibrated segmentation probabilities. Confidence is the maximum predicted class probability, not a validated uncertainty estimate.

## Interpretation

The generated scenes have simple artificial colors and geometry. Results demonstrate model execution and the export pipeline. They do not establish robustness on aerial photographs, performance on any public dataset, convergence of a full experiment or reproduction of the paper's numerical results. See [docs/demo_summary.json](docs/demo_summary.json) for measured outputs. Random-time noise losses vary substantially with timestep; do not infer convergence by comparing the first and last sampled losses.

The prepared model recovers broad vegetation/building/water regions but misses much of the narrow road class. This limitation is visible in the reference comparison and per-class synthetic metrics. A fixed-batch/fixed-noise loss diagnostic is included in the summary to separate training progress from random timestep variation.
