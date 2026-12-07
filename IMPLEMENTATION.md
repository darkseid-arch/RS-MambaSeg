# Paper-to-code implementation notes

## Reference and scope

The method reference is the supplied 21-page article, *Conditional Diffusion-Guided Visual State Space Model for Semantic Segmentation of Optical Remote Sensing Images*, IEEE JSTARS 19, 6253-6273 (2026), DOI [10.1109/JSTARS.2026.3655402](https://doi.org/10.1109/JSTARS.2026.3655402). The framework is called MambaSeg in the article.

This package contains newly written executable code grounded in that article. It is not a recovered archival training repository. The article identifies `darkseid-arch/RS-MambaSeg` as its code URL; no files from that URL were obtained for this implementation. Public article descriptions do not determine every tensor size, mask convention, random split or numerical operator. The choices below make those details reviewable.

## Mapping

| Paper | Implementation | Details |
| --- | --- | --- |
| Fig. 3 | `model.py::MambaSeg` | Four image scales, two EGMamba blocks per stage by default, symmetric decoder, cross-layer DiffFusion, per-stage FreEnhance |
| Fig. 4, Algorithm 1 | `diffusion.py::training_loss`, `sample` | Sampled noising; full reverse-loop training option; inference from a Gaussian field |
| Eqs. (6)-(11), Fig. 5 | `modules.py::EGMamba`, `EdgeAttention` | Channel LayerNorm, projection, spatial attention, Sobel gradients, learned edge weights, convolution/ReLU/BatchNorm and depthwise local mixing |
| Eqs. (12)-(16) | `scan.py::SelectiveSSM` | Stable negative diagonal A, input-dependent positive delta and B/C, skip D and four separate directional state units |
| Eqs. (17)-(27), Fig. 6 | `modules.py::DiffFusion` | Shared average-pool channel MLP, shared mean/max spatial attention, absolute difference, local max pooling and sigmoid gate |
| Eqs. (28)-(40), Fig. 7 | `modules.py::FreEnhance` | FFT, radial binary high/low bands, opposite-band Q/K/V attention, learned spectral fusion, inverse FFT and spatial residual |
| Eqs. (41)-(44) | `diffusion.py::Diffusion` | Gaussian forward corruption, noise MSE, semantic CE, equal weights |

## Architecture choices

The dataset presets use widths `(48,96,192,384)`, depths `(2,2,2,2)`, state dimension 16, expansion 2, patch stride 4, and 2x downsampling. These widths, state size and expansion are configurable choices because the article does not fully enumerate them. Downsampling uses stride-2 convolutions; upsampling uses bilinear interpolation followed by 1x1 projection, rather than an unprovided exact patch-expansion implementation. Inputs pad on the right/bottom to multiples of 32 and outputs crop back to the requested dimensions.

Image features are computed once per sampling call and reused at all reverse steps. A 64-dimensional sinusoidal embedding receives normalized diffusion time, passes through an MLP and conditions each decoder scale. The noisy K-channel semantic field is patch-embedded and pooled to the decoder bottleneck. A learned K-to-K segmentation projection acts on the reconstructed semantic field; it starts as an identity mapping.

The paper's text mentions 75.44M parameters and an R18-VMamba-T variant while the main figure presents EGMamba blocks in both branches. It does not supply a complete construction connecting these variants. This implementation follows the main EGMamba encoder/decoder design and does not silently add a ResNet-18 or claim to match that parameter total. `profile_model.py` records the actual parameter count and one-call behavior.

## EGMamba and selective recurrence

For each direction, channels have independent diagonal state coefficients `A=-exp(A_log)`. Per-token linear projections produce delta (softplus positive), B and C. The update is:

```text
a_t = exp(delta_t * A)
h_t = a_t * h_(t-1) + delta_t * B_t * u_t
y_t = sum_state(C_t * h_t) + D * u_t
```

B/C vary with input and are shared across channels within a directional unit. Four units have independent parameters. Traversals are row-major, column-major and their reverses, restored to image coordinates and summed. The exact flattened orders are specified by `scan_sequences`; the article's directional illustration does not fully specify every traversal index.

`selective_scan_torch` uses chunked parallel affine prefix composition with checkpointed chunks. It is checked against a sequential recurrence for forward values and gradients. It avoids division by cumulative products and therefore avoids the common underflow failure of cumsum/cumprod ratio implementations. It is a portable reference, not a claim of fused-kernel speed or linear-work parallel execution: the within-chunk prefix uses logarithmic composition rounds.

The optional CUDA backend calls upstream `mamba_ssm.ops.selective_scan_interface.selective_scan_fn` with the same discretization and parameter shapes. It fails explicitly when CUDA or that dependency is unavailable. Backend parity was not measured locally.

Fig. 5 depicts the edge block before the depthwise convolution. The implementation follows that ordering and retains the gated projection and residual path shown in the figure. The Sobel operator acts on the channel mean after spatial attention; absolute horizontal/vertical gradients feed a 3x3/ReLU/1x1/sigmoid gate. Eq. (8) does not define channel reduction or gradient aggregation. DiffFusion's unspecified MaxPool is a 3x3, stride-1 local maximum preserving size. Its channel and spatial attentions share weights between condition and generation branches.

## Complex frequency operations

The article applies normalization, real activations and attention to Fourier features but does not define their complex-valued semantics or the band cutoff. This package explicitly uses:

1. Channel LayerNorm and 1x1 reduction before an orthonormal full 2D FFT.
2. A radial cutoff of 0.15 cycles/pixel using `fftfreq` distances. DC is the origin in unshifted storage. High/low masks are disjoint and exhaustive.
3. Real and imaginary spectral parts concatenated as channels. Ordinary learned projections operate on this real representation; no phase is discarded before attention.
4. Two opposite-band full token attention branches using `softmax(QK^T/sqrt(d))V`. Queries are chunked; keys and values retain all spatial frequency tokens. Zero-masked bins remain part of the tensor, as in Eq. (30). No hidden spectral pooling is performed.
5. Summation, channel normalization, 1x1 projection and ReLU on packed features, followed by reconstruction of a complex spectrum.
6. Hermitian projection `0.5*(Z[k]+conj(Z[-k]))` before inverse FFT to ensure a real spatial result, including DC/Nyquist bins, followed by a residual addition.

Fig. 7 depicts branch residual paths while Eq. (39) specifies the sum/projection fusion. The code uses the latter fusion. The additional Hermitian projection is an explicit numerical choice. Frequency attention has quadratic token arithmetic even though the state scan has efficient recurrence structure. Query chunking bounds the attention matrix workspace; it does not turn full spectral attention into linear complexity.

## Semantic diffusion and noise parameterization

Class labels become K-channel one-hot fields in `[-1,1]`. Ignored pixels get a neutral zero clean field and are excluded from both losses. The model receives the image, noisy field and normalized time. It never receives target labels at inference.

The denoiser produces a clean-field estimate `f_theta(x_t,t,c)` and converts it analytically to a noise prediction:

```text
eps_theta = (x_t - sqrt(alpha_bar_t) * f_theta) / sqrt(1-alpha_bar_t)
```

MSE is still computed against noise as in Eq. (42), with no SNR reweighting. This x0 parameterization preserves independent pixel noise through the analytic path rather than forcing a stride-4 decoder to copy full-resolution Gaussian noise. It is a code-level choice absent from the article. Its MSE magnitudes are strongly time-dependent, particularly at the smallest beta; individual randomly sampled loss values are not comparable convergence measurements.

`unroll` follows Algorithm 1: one training timestep is sampled for the batch, the model visits all reverse states down to 1, and all steps remain differentiable. At each visited state the target noise is derived from that state's detached value and the known clean field. MSE is averaged across visited steps; CE supervises the final clean estimate. The article does not specify per-step supervision aggregation or gradients through generated states. `single` instead follows the sampled-time expectation in Eq. (42), with CE on its clean estimate. The CPU demo uses single-step training. The dataset presets use unroll; resource requirements should be measured for your hardware.

## Noise schedule and inference

The paper specifies a linear schedule, 20 training steps and 50 inference steps, but no beta endpoints, timestep mapping or explicit sampler update. Defaults are:

```text
beta_i = linspace(0.0001, 0.65, 20)
log_alpha_bar_0 = 0
log_alpha_bar_i = sum_(j<=i) log(1-beta_j)
```

The endpoint cumulative alpha is about 0.000152, so the terminal state is close to Gaussian noise. Applying common 1000-step beta endpoints directly to only 20 steps would leave substantial clean-label signal and would not justify starting inference from pure noise.

Both training and inference evaluate the same piecewise-linear interpolation of `log_alpha_bar` at normalized time. Thus inference with 50 steps traverses the same noise curve, instead of indexing 50 distinct entries of a 20-entry embedding. Interpolated time values are an approximation, not an exact recovered original protocol.

The reverse update is deterministic DDIM (`eta=0`): reconstruct and clip x0 to `[-1,1]`, then combine it with the estimated noise at the next alpha. A seeded Gaussian initial field is the only sampling randomness. Reverse posterior variance, alternative samplers and classifier-free guidance are not specified by the article and are not claimed here. See the [DDIM paper](https://arxiv.org/abs/2010.02502).

## Data and experiment protocol

The supplied paper states Adam (`lr=1e-4`, `weight_decay=5e-3`), cosine scheduling, batch size 8, 300 epochs, 512x512 training inputs and equal MSE/CE weights. The presets preserve these stated values. Random flips/90-degree rotations, gradient clipping at 5 and validation-based model selection are explicit implementation choices. Kaiming initialization follows the reference cited in the article, with a zero clean-field head and identity semantic projection for a stable initial prediction.

ISPRS label colors map to six classes and include clutter. LoveDA raw zero is ignored, while raw one becomes valid background class zero. RGBIR band indices must be verified per data source. No scene IDs, hidden test annotations, fixed random crop coordinates, pretrained weights, DSM use, boundary erosion or exact original validation split are inferred from class counts alone.

Default evaluation resizes image conditions to 512x512 and restores predicted probabilities to original dimensions before scoring. Native tiled evaluation is also available and must be reported separately. Metrics use dataset-level confusion counts, not means of per-image IoUs. Classes absent from both labels and predictions are excluded from macro means and reported as null. A false prediction for an otherwise absent class gives that class zero IoU and remains included.

No real benchmark has been trained or evaluated in this environment. The demo uses separate procedural seeds and a compact architecture; its metrics are explicitly synthetic. Checkpoints, data licenses, GPU acceleration, end-to-end latency, original paper scores and the 75.44M complexity claim require independent validation.
