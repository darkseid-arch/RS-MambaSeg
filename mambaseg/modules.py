"""EGMamba, DiffFusion and complex-spectrum FreEnhance."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from .scan import SelectiveSSM, scan_sequences, merge_sequences


class LayerNorm2d(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x):
        return torch.sigmoid(self.conv(torch.cat((x.mean(1, keepdim=True), x.amax(1, keepdim=True)), 1)))


class EdgeAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.sa = SpatialAttention()
        kernel = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8
        self.register_buffer('sobel', torch.stack((kernel, kernel.T))[:, None])
        self.attention = nn.Sequential(nn.Conv2d(2, channels, 3, padding=1), nn.ReLU(),
                                       nn.Conv2d(channels, channels, 1), nn.Sigmoid())
        self.fuse = nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(channels))

    def forward(self, x):
        # Edge gradients of the spatially attended channel-mean feature.
        attended = (x * self.sa(x)).mean(1, keepdim=True)
        edge = F.conv2d(attended, self.sobel, padding=1).abs()
        return self.fuse(x + x * self.attention(edge))


class EGMamba(nn.Module):
    def __init__(self, channels, state_dim=16, expansion=2, backend='torch', edge=True):
        super().__init__()
        inner = channels * expansion
        self.norm = LayerNorm2d(channels)
        self.proj = nn.Conv2d(channels, 2 * inner, 1)
        self.edge = EdgeAttention(inner) if edge else nn.Identity()
        self.depthwise = nn.Conv2d(inner, inner, 3, padding=1, groups=inner)
        self.scans = nn.ModuleList([SelectiveSSM(inner, state_dim, backend) for _ in range(4)])
        self.out_norm = LayerNorm2d(inner)
        self.out = nn.Conv2d(inner, channels, 1)

    def forward(self, x):
        u, gate = self.proj(self.norm(x)).chunk(2, 1)
        u = F.silu(self.depthwise(self.edge(u)))
        y = merge_sequences([scan(seq) for scan, seq in zip(self.scans, scan_sequences(u))], *u.shape[-2:])
        return x + self.out(self.out_norm(y) * F.silu(gate))


class DiffFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        reduced = max(1, channels // 4)
        self.channel = nn.Sequential(nn.Conv2d(channels, reduced, 1), nn.ReLU(),
                                     nn.Conv2d(reduced, channels, 1), nn.Sigmoid())
        self.spatial = SpatialAttention()
        self.gate = nn.Conv2d(channels, channels, 1)

    def attend(self, x):
        x = x * self.channel(x.mean((2, 3), keepdim=True))
        return x * self.spatial(x)

    def forward(self, condition, generation):
        c, g = self.attend(condition), self.attend(generation)
        difference = F.max_pool2d((c - g).abs(), 3, stride=1, padding=1)
        gate = self.gate(difference).sigmoid()
        return gate * c + (1 - gate) * g


def frequency_masks(height, width, cutoff, device):
    """DC-centered radial masks in the unshifted FFT indexing convention."""
    fy = torch.fft.fftfreq(height, device=device)[:, None]
    fx = torch.fft.fftfreq(width, device=device)[None, :]
    low = (fx.square() + fy.square()).sqrt() <= cutoff
    return low, ~low


def hermitian_project(z):
    """Guarantee a real inverse FFT, including DC and Nyquist bins."""
    h, w = z.shape[-2:]
    iy = (-torch.arange(h, device=z.device)) % h
    ix = (-torch.arange(w, device=z.device)) % w
    conjugate_partner = z.index_select(-2, iy).index_select(-1, ix).conj()
    return (z + conjugate_partner) * .5


class CrossFrequency(nn.Module):
    def __init__(self, channels, query_chunk=128):
        super().__init__()
        self.chunk = query_chunk
        self.q = nn.Conv2d(channels, channels, 1, bias=False)
        self.k = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=False),
                               nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False))
        self.v = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=False),
                               nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False))

    def forward(self, source, context):
        b, c, h, w = source.shape
        q = self.q(source).flatten(2).transpose(1, 2)
        k = self.k(context).flatten(2).transpose(1, 2)
        v = self.v(context).flatten(2).transpose(1, 2)
        # Exact token attention, chunked queries; no pooling or frequency tokens dropped.
        parts = [F.scaled_dot_product_attention(part[:, None], k[:, None], v[:, None], dropout_p=0.)[:, 0]
                 for part in q.split(self.chunk, 1)]
        return torch.cat(parts, 1).transpose(1, 2).reshape(b, c, h, w)


class FreEnhance(nn.Module):
    def __init__(self, channels, cutoff=.15, query_chunk=128):
        super().__init__()
        if not 0 < cutoff < math.sqrt(.5):
            raise ValueError('Frequency cutoff must be between zero and sqrt(0.5) cycles/pixel')
        reduced = max(2, channels // 2)
        self.cutoff = cutoff
        self.input = nn.Sequential(LayerNorm2d(channels), nn.Conv2d(channels, reduced, 1))
        # Real and imaginary components are packed as channels for real-valued layers.
        self.high_to_low = CrossFrequency(2 * reduced, query_chunk)
        self.low_to_high = CrossFrequency(2 * reduced, query_chunk)
        self.output = nn.Sequential(LayerNorm2d(2 * reduced), nn.Conv2d(2 * reduced, 2 * channels, 1), nn.ReLU())

    def forward(self, x):
        original_dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            z = torch.fft.fft2(self.input(x).float(), norm='ortho')
            low, high = frequency_masks(*z.shape[-2:], self.cutoff, z.device)
            packed = torch.cat((z.real, z.imag), 1)
            lf, hf = packed * low, packed * high
            enhanced = self.low_to_high(hf, lf) + self.high_to_low(lf, hf)
            real, imag = self.output(enhanced).chunk(2, 1)
            spectrum = hermitian_project(torch.complex(real, imag))
            return (x + torch.fft.ifft2(spectrum, norm='ortho').real).to(original_dtype)
