"""Shared noise-time curve for different training and inference step counts."""
from dataclasses import asdict, dataclass
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class DiffusionConfig:
    train_steps: int = 20
    inference_steps: int = 50
    beta_start: float = .0001
    beta_end: float = .65
    mse_weight: float = .5
    ce_weight: float = .5
    training_mode: str = 'unroll'

    def __post_init__(self):
        if self.train_steps < 2 or self.inference_steps < 1:
            raise ValueError('Need train_steps >= 2 and inference_steps >= 1')
        if not 0 < self.beta_start <= self.beta_end < 1:
            raise ValueError('Need 0 < beta_start <= beta_end < 1')
        if self.training_mode not in ('unroll', 'single'):
            raise ValueError('training_mode must be unroll or single')
        if min(self.mse_weight, self.ce_weight) < 0 or self.mse_weight + self.ce_weight <= 0:
            raise ValueError('Loss weights must be nonnegative with a positive sum')

    def to_dict(self):
        return asdict(self)


class Diffusion(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or DiffusionConfig()
        betas = torch.linspace(self.config.beta_start, self.config.beta_end, self.config.train_steps, dtype=torch.float64)
        log_ab = torch.cat((torch.zeros(1, dtype=torch.float64), torch.log1p(-betas).cumsum(0)))
        self.register_buffer('log_alpha_bar', log_ab.float())

    def alpha_bar(self, t):
        """t in [0,1], piecewise-linear log cumulative alpha interpolation."""
        position = t.float().clamp(0, 1) * self.config.train_steps
        left = position.floor().long().clamp(max=self.config.train_steps - 1)
        fraction = position - left
        return ((1 - fraction) * self.log_alpha_bar[left] + fraction * self.log_alpha_bar[left + 1]).exp()

    def coefficients(self, t):
        ab = self.alpha_bar(t)[:, None, None, None]
        return ab.sqrt(), (1 - ab).clamp_min(0).sqrt()

    def q_sample(self, clean, t, noise=None):
        noise = torch.randn_like(clean) if noise is None else noise
        a, b = self.coefficients(t)
        return a * clean + b * noise

    def predict_clean(self, noisy, eps, t):
        a, b = self.coefficients(t)
        return (noisy - b * eps) / a.clamp_min(1e-8)

    def step(self, noisy, eps, t, next_t):
        """Deterministic DDIM transition on the same cumulative-alpha curve."""
        clean = self.predict_clean(noisy, eps, t).clamp(-1, 1)
        a, b = self.coefficients(next_t)
        return a * clean + b * eps

    def training_loss(self, model, image, labels, ignore_index=255, step=None, noise=None):
        valid = labels != ignore_index
        if not valid.any():
            raise ValueError('Training batch has no valid semantic labels')
        if ((labels[valid] < 0) | (labels[valid] >= model.config.num_classes)).any():
            raise ValueError('Label outside configured class range')
        clean = F.one_hot(labels.masked_fill(~valid, 0), model.config.num_classes).permute(0, 3, 1, 2).float() * 2 - 1
        clean = clean * valid[:, None]
        s = int(torch.randint(1, self.config.train_steps + 1, ()).item()) if step is None else int(step)
        if not 1 <= s <= self.config.train_steps:
            raise ValueError('Training step must be in 1..train_steps')
        t = image.new_full((image.shape[0],), s / self.config.train_steps)
        initial_noise = torch.randn_like(clean) if noise is None else noise
        noisy = self.q_sample(clean, t, initial_noise)
        conditions = model.encode(image)
        losses = []
        steps = range(s, 0, -1) if self.config.training_mode == 'unroll' else (s,)
        for current in steps:
            t = image.new_full((image.shape[0],), current / self.config.train_steps)
            a, b = self.coefficients(t)
            eps = model.denoise(noisy, t, conditions, (a, b)).float()
            # Supervise the current state, including model-generated states in unroll mode.
            target_eps = ((noisy.detach() - a * clean) / b.clamp_min(1e-8)).detach()
            losses.append(((eps - target_eps).square() * valid[:, None]).sum() / (valid.sum() * clean.shape[1]))
            final_clean = self.predict_clean(noisy, eps, t)
            if self.config.training_mode == 'unroll' and current > 1:
                next_t = image.new_full(t.shape, (current - 1) / self.config.train_steps)
                noisy = self.step(noisy, eps, t, next_t)
        with torch.autocast(device_type=image.device.type, enabled=False):
            logits = model.segmentation_head(final_clean.float())
        ce = F.cross_entropy(logits, labels, ignore_index=ignore_index)
        mse = torch.stack(losses).mean()
        total = self.config.mse_weight * mse + self.config.ce_weight * ce
        return {'total': total, 'mse': mse, 'ce': ce, 'sampled_step': s}

    @torch.no_grad()
    def sample(self, model, image, steps=None, seed=0, return_trajectory=False):
        if model.training:
            raise ValueError('Call model.eval() before sampling')
        steps = self.config.inference_steps if steps is None else int(steps)
        if steps < 1:
            raise ValueError('Sampling steps must be positive')
        generator = torch.Generator(device=image.device).manual_seed(seed)
        noisy = torch.randn((image.shape[0], model.config.num_classes, *image.shape[-2:]),
                            generator=generator, device=image.device)
        conditions = model.encode(image)
        trajectory = []
        for k in range(steps, 0, -1):
            t = image.new_full((image.shape[0],), k / steps)
            next_t = image.new_full(t.shape, (k - 1) / steps)
            eps = model.denoise(noisy, t, conditions, self.coefficients(t))
            noisy = self.step(noisy, eps, t, next_t)
            if return_trajectory:
                probability = model.segmentation_head(noisy).softmax(1)
                trajectory.append({'remaining': k - 1, 'probabilities': probability.cpu()})
        probabilities = model.segmentation_head(noisy).softmax(1)
        return {'probabilities': probabilities, 'trajectory': trajectory}
