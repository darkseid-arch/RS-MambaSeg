"""Original-size prediction by resize or overlapping probability tiles."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

PALETTE = np.array([(226, 232, 240), (80, 130, 246), (41, 200, 201), (48, 160, 94),
                    (255, 205, 77), (239, 92, 120), (166, 118, 236)], dtype=np.uint8)


def positions(length, tile, stride):
    if length <= tile:
        return [0]
    result = list(range(0, length - tile + 1, stride))
    if result[-1] != length - tile:
        result.append(length - tile)
    return result


@torch.no_grad()
def predict(model, diffusion, image, size=512, mode='resize', overlap=128, steps=None, seed=0):
    if size < 32:
        raise ValueError('Inference size must be >=32')
    if image.ndim != 3:
        raise ValueError('Inference expects a single CHW image')
    h, w = image.shape[-2:]
    if mode == 'resize':
        x = F.interpolate(image[None], size=(size, size), mode='bilinear', align_corners=False)
        p = diffusion.sample(model, x, steps, seed)['probabilities']
        return F.interpolate(p, size=(h, w), mode='bilinear', align_corners=False)[0]
    if mode != 'tile' or not 0 <= overlap < size:
        raise ValueError('Use resize or tile, with 0 <= overlap < tile size')
    padded = F.pad(image, (0, max(0, size - w), 0, max(0, size - h)))
    result = image.new_zeros(model.config.num_classes, *padded.shape[-2:])
    weights = image.new_zeros(1, *padded.shape[-2:])
    axis = torch.hann_window(size, periodic=False, device=image.device).clamp_min(.02)
    blend = axis[:, None] * axis[None, :]
    counter = 0
    for top in positions(padded.shape[-2], size, size - overlap):
        for left in positions(padded.shape[-1], size, size - overlap):
            patch = padded[:, top:top + size, left:left + size]
            p = diffusion.sample(model, patch[None], steps, seed + counter)['probabilities'][0]
            result[:, top:top + size, left:left + size] += p * blend
            weights[:, top:top + size, left:left + size] += blend
            counter += 1
    return (result / weights.clamp_min(1e-8))[:, :h, :w]


def save_prediction(image, probabilities, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    p = probabilities.detach().cpu().numpy()
    labels = p.argmax(0).astype(np.uint8)
    np.save(output / 'probabilities.npy', p.astype(np.float32))
    Image.fromarray(labels).save(output / 'labels.png')
    color = PALETTE[labels % len(PALETTE)]
    Image.fromarray(color).save(output / 'color.png')
    display = image.detach().cpu().numpy().transpose(1, 2, 0)
    display = np.clip(display[..., :3] * 255, 0, 255).astype(np.uint8)
    if display.shape[-1] == 3:
        Image.fromarray((.45 * display + .55 * color).astype(np.uint8)).save(output / 'overlay.png')
