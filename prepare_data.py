"""Build manifests and split source-scene groups before generating patches."""
import argparse
import json
import os
from pathlib import Path
import random
import re
from mambaseg.data import load_manifest, assert_disjoint


def write_manifest(rows, path):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    result = []
    for row in rows:
        entry = dict(row)
        for key in ('image', 'mask'):
            if key in entry:
                entry[key] = os.path.relpath(entry[key], path.parent).replace('\\', '/')
        result.append(entry)
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    m = sub.add_parser('manifest')
    m.add_argument('--images', required=True)
    m.add_argument('--masks', required=True)
    m.add_argument('--image-glob', default='**/*.png')
    m.add_argument('--mask-extension', default='.png')
    m.add_argument('--mask-suffix', default='')
    m.add_argument('--group-regex', help='First capture group is source scene ID; otherwise relative image stem')
    m.add_argument('--output', required=True)
    s = sub.add_parser('split')
    s.add_argument('--manifest', required=True)
    s.add_argument('--val-fraction', type=float, default=.2)
    s.add_argument('--seed', type=int, default=42)
    s.add_argument('--output', required=True)
    l = sub.add_parser('loveda')
    l.add_argument('--root', required=True)
    l.add_argument('--output', required=True)
    d = sub.add_parser('synthetic')
    d.add_argument('--output', default='data/synthetic')
    d.add_argument('--size', type=int, default=48)
    args = parser.parse_args()
    if args.command == 'manifest':
        images, masks = Path(args.images).resolve(), Path(args.masks).resolve()
        rows = []
        for image in sorted(images.glob(args.image_glob)):
            if not image.is_file():
                continue
            rel = image.relative_to(images)
            mask = masks / rel.parent / (image.stem + args.mask_suffix + args.mask_extension)
            if not mask.is_file():
                raise FileNotFoundError(mask)
            match = re.search(args.group_regex, rel.as_posix()) if args.group_regex else None
            if args.group_regex and (match is None or match.lastindex is None):
                raise ValueError(f'group-regex must capture source ID for {image}')
            group = match.group(1) if match else rel.with_suffix('').as_posix()
            rows.append({'image': str(image), 'mask': str(mask), 'group': group})
        if not rows:
            raise ValueError('No images matched')
        write_manifest(rows, args.output)
        load_manifest(args.output)
    elif args.command == 'split':
        rows = load_manifest(args.manifest)
        groups = sorted({r['group'] for r in rows})
        if len(groups) < 2 or not 0 < args.val_fraction < 1:
            raise ValueError('Need >=2 source groups and 0<val-fraction<1')
        random.Random(args.seed).shuffle(groups)
        count = max(1, min(len(groups) - 1, round(len(groups) * args.val_fraction)))
        selected = set(groups[:count])
        train = [r for r in rows if r['group'] not in selected]
        val = [r for r in rows if r['group'] in selected]
        assert_disjoint(train, val)
        write_manifest(train, Path(args.output) / 'train.json')
        write_manifest(val, Path(args.output) / 'val.json')
    elif args.command == 'loveda':
        root = Path(args.root).resolve()
        all_splits = []
        # Test masks are not public: do not invent test labels or scores.
        for split in ('Train', 'Val'):
            rows = []
            for domain in ('Urban', 'Rural'):
                folder = root / split / domain
                files = sorted((folder / 'images_png').glob('*.png'))
                if not files:
                    raise FileNotFoundError(f'No images in {folder / "images_png"}')
                for image in files:
                    mask = folder / 'masks_png' / image.name
                    if not mask.is_file():
                        raise FileNotFoundError(mask)
                    rows.append({'image': str(image), 'mask': str(mask), 'group': f'{split}/{domain}/{image.stem}'})
            write_manifest(rows, Path(args.output) / f'{split.lower()}.json')
            all_splits.append(rows)
        assert_disjoint(*all_splits)
    else:
        import numpy as np
        from PIL import Image
        from mambaseg.synthetic import make_scene
        if args.size < 32:
            raise ValueError('Synthetic size must be >=32')
        root = Path(args.output).resolve()
        root.mkdir(parents=True, exist_ok=True)
        for split, seeds in [('train', range(21, 29)), ('val', range(801, 803)), ('test', range(901, 903))]:
            rows = []
            for seed in seeds:
                image, mask = make_scene(seed, args.size)
                ip, mp = root / f'{seed}.png', root / f'{seed}_mask.png'
                Image.fromarray(image).save(ip)
                Image.fromarray(mask.astype(np.uint8)).save(mp)
                rows.append({'image': str(ip), 'mask': str(mp), 'group': f'synthetic-{seed}'})
            write_manifest(rows, root / 'manifests' / f'{split}.json')
    print(f'Manifests written to {args.output}')


if __name__ == '__main__':
    main()
