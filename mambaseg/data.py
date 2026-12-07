"""Manifest datasets, explicit channel selection and semantic label decoding."""
import json
from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torch.nn import functional as F

ISPRS_COLORS = [(255, 255, 255), (0, 0, 255), (0, 255, 255), (0, 255, 0), (255, 255, 0), (255, 0, 0)]
ISPRS_CLASSES = ['impervious', 'building', 'low_vegetation', 'tree', 'car', 'clutter']
LOVEDA_CLASSES = ['background', 'building', 'road', 'water', 'barren', 'forest', 'agriculture']


def read_array(path):
    path = Path(path)
    if path.suffix.lower() == '.npy':
        return np.load(path, allow_pickle=False)
    if path.suffix.lower() in ('.tif', '.tiff'):
        import tifffile
        return tifffile.imread(path)
    with Image.open(path) as image:
        return np.array(image)


def read_image(path, channels=(0, 1, 2), scale=255.):
    a = read_array(path)
    if a.ndim != 3 or a.shape[-1] > 16:
        raise ValueError(f'Expected HWC image with <=16 bands: {path}')
    if not channels or min(channels) < 0 or max(channels) >= a.shape[-1] or scale <= 0:
        raise ValueError(f'Invalid channels/scale for {path}')
    a = a[..., list(channels)].astype(np.float32) / scale
    if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError(f'Image values outside [0,1]; configure image_scale for {path}')
    return torch.from_numpy(a.copy()).permute(2, 0, 1)


def read_label(path, mode, num_classes, ignore_index=255):
    a = read_array(path)
    if mode == 'isprs':
        if a.ndim != 3 or a.shape[-1] < 3:
            raise ValueError('ISPRS labels must be RGB color masks')
        result = np.full(a.shape[:2], -1, dtype=np.int64)
        for i, color in enumerate(ISPRS_COLORS):
            result[(a[..., :3] == color).all(-1)] = i
        if (result < 0).any():
            raise ValueError(f'Unknown ISPRS label colors in {path}')
    else:
        if a.ndim != 2:
            raise ValueError('Indexed/LoveDA masks must be single-channel, not RGB')
        result = a.astype(np.int64)
        if mode == 'loveda':
            if not np.isin(result, np.arange(8)).all():
                raise ValueError('LoveDA raw IDs must be 0..7')
            result = np.where(result == 0, ignore_index, result - 1)
        elif mode != 'indexed':
            raise ValueError('label_mode must be indexed, isprs or loveda')
    valid = result != ignore_index
    if ((result[valid] < 0) | (result[valid] >= num_classes)).any():
        raise ValueError(f'Invalid class IDs in {path}')
    return torch.from_numpy(result.copy())


def load_manifest(path, require_masks=True):
    path = Path(path).resolve()
    entries = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(entries, list) or not entries:
        raise ValueError('Manifest must be a nonempty JSON list')
    resolved = []
    for entry in entries:
        row = dict(entry)
        for key in ('image', 'mask'):
            if key not in row:
                if key == 'image' or require_masks:
                    raise ValueError(f'Missing {key} in {path}')
                continue
            p = (path.parent / row[key]).resolve()
            if not p.is_file():
                raise FileNotFoundError(p)
            row[key] = str(p)
        if 'group' not in row or not str(row['group']).strip():
            raise ValueError('Each entry needs a source-scene group before patching')
        row['group'] = str(row['group'])
        resolved.append(row)
    for key in ('image', 'mask'):
        values = [r[key].casefold() for r in resolved if key in r]
        if len(values) != len(set(values)):
            raise ValueError(f'Duplicate {key} paths in {path}')
    return resolved


def assert_disjoint(*splits):
    for i, left in enumerate(splits):
        for right in splits[i + 1:]:
            for key in ('image', 'mask', 'group'):
                a = {str(r[key]).casefold() for r in left if key in r}
                b = {str(r[key]).casefold() for r in right if key in r}
                if a & b:
                    raise ValueError(f'Data leakage: shared {key}: {sorted(a & b)[:3]}')


class SegmentationDataset(Dataset):
    def __init__(self, manifest, config, training=False):
        self.entries = load_manifest(manifest)
        self.config, self.training = config, training
        self.repeat = config.get('patches_per_scene', 1) if training else 1
        if self.repeat < 1:
            raise ValueError('patches_per_scene must be positive')

    def __len__(self):
        return len(self.entries) * self.repeat

    def __getitem__(self, index):
        row = self.entries[index // self.repeat]
        c = self.config
        x = read_image(row['image'], c.get('channels', [0, 1, 2]), c.get('image_scale', 255))
        y = read_label(row['mask'], c.get('label_mode', 'indexed'), c['num_classes'], c.get('ignore_index', 255))
        if x.shape[-2:] != y.shape:
            raise ValueError(f'Image/mask dimensions differ: {row["image"]}')
        if self.training:
            size = c.get('crop_size', 512)
            if size < 32:
                raise ValueError('crop_size must be >=32')
            ph, pw = max(0, size - y.shape[0]), max(0, size - y.shape[1])
            x = F.pad(x, (0, pw, 0, ph))
            y = F.pad(y, (0, pw, 0, ph), value=c.get('ignore_index', 255))
            top, left = random.randint(0, y.shape[0] - size), random.randint(0, y.shape[1] - size)
            x, y = x[:, top:top + size, left:left + size], y[top:top + size, left:left + size]
            if random.random() < .5:
                x, y = x.flip(-1), y.flip(-1)
            if random.random() < .5:
                x, y = x.flip(-2), y.flip(-2)
            k = random.randrange(4)
            x, y = x.rot90(k, (-2, -1)), y.rot90(k, (-2, -1))
        return x.contiguous(), y.contiguous(), row['image']
