"""Four-scale image encoder and time-conditioned diffusion decoder."""
from dataclasses import asdict, dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from .modules import EGMamba, DiffFusion, FreEnhance


@dataclass
class ModelConfig:
    num_classes: int = 6
    in_channels: int = 3
    widths: tuple = (48, 96, 192, 384)
    depths: tuple = (2, 2, 2, 2)
    state_dim: int = 16
    expansion: int = 2
    backend: str = 'torch'
    edge: bool = True
    fusion: bool = True
    frequency: bool = True
    frequency_cutoff: float = .15
    attention_chunk: int = 128

    def __post_init__(self):
        self.widths, self.depths = tuple(self.widths), tuple(self.depths)
        if len(self.widths) != 4 or len(self.depths) != 4 or min(*self.widths, *self.depths, self.state_dim, self.expansion, self.attention_chunk) < 1:
            raise ValueError('Need four positive stage widths/depths and positive state/expansion/chunk sizes')
        if self.num_classes < 2 or self.in_channels < 1:
            raise ValueError('Need at least two classes and a positive input channel count')

    def to_dict(self):
        return asdict(self)


class TimeEmbedding(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))

    def forward(self, t):
        frequency = torch.exp(torch.arange(self.dim // 2, device=t.device) * (-math.log(10000) / (self.dim // 2 - 1)))
        phase = t[:, None].float() * 1000 * frequency[None]
        return self.mlp(torch.cat((phase.sin(), phase.cos()), -1))


class MambaSeg(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config

        def stage(width, depth):
            return nn.Sequential(*[EGMamba(width, c.state_dim, c.expansion, c.backend, c.edge) for _ in range(depth)])

        self.patch = nn.Conv2d(c.in_channels, c.widths[0], 4, stride=4)
        self.encoder = nn.ModuleList([stage(w, d) for w, d in zip(c.widths, c.depths)])
        self.merging = nn.ModuleList([nn.Conv2d(a, b, 2, stride=2) for a, b in zip(c.widths[:-1], c.widths[1:])])
        self.noise_patch = nn.Conv2d(c.num_classes, c.widths[-1], 4, stride=4)
        self.time = TimeEmbedding()
        self.time_projections = nn.ModuleList([nn.Linear(64, w) for w in c.widths])
        self.decoder = nn.ModuleList([stage(w, d) for w, d in zip(c.widths, c.depths)])
        self.fusions = nn.ModuleList([DiffFusion(w) if c.fusion else nn.Identity() for w in c.widths])
        self.frequencies = nn.ModuleList([FreEnhance(w, c.frequency_cutoff, c.attention_chunk) if c.frequency else nn.Identity() for w in c.widths])
        self.expanding = nn.ModuleList([nn.Conv2d(b, a, 1) for a, b in zip(c.widths[:-1], c.widths[1:])])
        self.clean_head = nn.Conv2d(c.widths[0], c.num_classes, 1)
        self.segmentation_head = nn.Conv2d(c.num_classes, c.num_classes, 1)
        self.apply(self.initialize)
        with torch.no_grad():
            self.clean_head.weight.zero_()
            self.clean_head.bias.zero_()
            self.segmentation_head.weight.zero_()
            for i in range(c.num_classes):
                self.segmentation_head.weight[i, i, 0, 0] = 1
            self.segmentation_head.bias.zero_()

    @staticmethod
    def initialize(module):
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        # Keep selective delta positive and initially small after generic initialization.
        if hasattr(module, 'delta_proj'):
            nn.init.constant_(module.delta_proj.bias, -3.)

    def encode(self, image):
        if image.ndim != 4 or image.shape[1] != self.config.in_channels:
            raise ValueError('Image must be BCHW with configured channels')
        h, w = image.shape[-2:]
        x = self.patch(F.pad(image, (0, (-w) % 32, 0, (-h) % 32)))
        features = []
        for i, block in enumerate(self.encoder):
            x = block(x)
            features.append(x)
            if i < 3:
                x = self.merging[i](x)
        return features

    def denoise(self, noisy, t, conditions, coefficients):
        embedding = self.time(t)
        # Noisy semantic field is embedded at stride 4 then pooled to the bottleneck.
        h, w = noisy.shape[-2:]
        padded = F.pad(noisy, (0, (-w) % 32, 0, (-h) % 32))
        x = F.adaptive_avg_pool2d(self.noise_patch(padded), conditions[-1].shape[-2:])
        for i in range(3, -1, -1):
            x = x + self.time_projections[i](embedding)[:, :, None, None]
            x = self.fusions[i](conditions[i], x) if self.config.fusion else x + conditions[i]
            x = self.frequencies[i](self.decoder[i](x))
            if i:
                x = self.expanding[i - 1](F.interpolate(x, size=conditions[i - 1].shape[-2:], mode='bilinear', align_corners=False))
        clean = F.interpolate(self.clean_head(x), size=padded.shape[-2:], mode='bilinear', align_corners=False)[..., :h, :w]
        a, b = coefficients
        # An x0-parameterized noise predictor preserves pixelwise Gaussian noise
        # analytically instead of requiring a downsampled feature map to copy it.
        return (noisy - a * clean) / b.clamp_min(1e-8)

    def forward(self, image, noisy, t, coefficients):
        return self.denoise(noisy, t, self.encode(image), coefficients)
