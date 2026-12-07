"""Procedural aerial-like scenes; no geographic or benchmark content."""
import numpy as np
from PIL import Image, ImageDraw

CLASSES = ['vegetation', 'building', 'road', 'water']


def make_scene(seed, size=48):
    rng = np.random.default_rng(seed)
    mask = Image.new('L', (size, size), 0)
    draw = ImageDraw.Draw(mask)
    road = int(rng.integers(size // 3, 2 * size // 3))
    draw.line([(0, road), (size, road + size // 7)], fill=2, width=max(3, size // 8))
    draw.line([(road, 0), (road - size // 5, size)], fill=2, width=max(2, size // 12))
    draw.ellipse((int(.68 * size), int(.53 * size), int(1.08 * size), int(1.1 * size)), fill=3)
    for _ in range(6):
        x, y = rng.integers(1, max(2, size - size // 5), 2)
        width, height = rng.integers(max(3, size // 10), max(4, size // 4), 2)
        draw.rectangle((int(x), int(y), int(x + width), int(y + height)), fill=1)
    labels = np.array(mask, dtype=np.int64)
    colors = np.array([(64, 131, 72), (197, 96, 65), (177, 177, 172), (43, 100, 166)], dtype=float)
    rgb = colors[labels] + rng.normal(0, 7, (size, size, 3))
    return np.clip(rgb, 0, 255).astype(np.uint8), labels
