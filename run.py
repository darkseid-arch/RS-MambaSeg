"""Train, evaluate and predict with MambaSeg."""
import argparse
import json
from pathlib import Path
import time
import torch
from gpu_runtime import Precision, floats, require_device
from torch.utils.data import DataLoader

from mambaseg import MambaSeg, ModelConfig, Diffusion, DiffusionConfig
from mambaseg.checkpoint import seed_everything, rng_state, restore_rng, atomic_save, load_checkpoint
from mambaseg.data import SegmentationDataset, load_manifest, assert_disjoint, read_image
from mambaseg.inference import predict, save_prediction
from mambaseg.metrics import SegmentationMetrics


def json_write(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def resolve_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding='utf-8'))
    for name in ('train', 'val', 'test'):
        if config.get('data', {}).get(name):
            config['data'][name] = str((path.parent / config['data'][name]).resolve())
    ModelConfig(**config['model'])
    DiffusionConfig(**config['diffusion'])
    if config['model']['num_classes'] != config['data']['num_classes']:
        raise ValueError('Model/data class counts differ')
    if len(config['data'].get('channels', [0, 1, 2])) != config['model'].get('in_channels', 3):
        raise ValueError('Model/data channel counts differ')
    return config


@torch.no_grad()
def evaluate(model, diffusion, dataset, device, size, mode, steps, seed, overlap=128):
    model.eval()
    metric = SegmentationMetrics(model.config.num_classes, dataset.config.get('ignore_index', 255))
    for i in range(len(dataset)):
        image, labels, _ = dataset[i]
        p = predict(model, diffusion, image.to(device), size, mode, overlap, steps, seed + i)
        metric.update(p.argmax(0).cpu().numpy(), labels.numpy())
    return metric.results()


def train(args):
    c = resolve_config(args.config)
    tc, dc = c['training'], c['data']
    seed_everything(tc.get('seed', 42))
    train_set = SegmentationDataset(dc['train'], dc, True)
    val_set = SegmentationDataset(dc['val'], dc)
    splits = [train_set.entries, val_set.entries]
    if dc.get('test'):
        splits.append(load_manifest(dc['test']))
    assert_disjoint(*splits)
    # workers=0 permits exact restoration of Python crop/augmentation RNG at epoch boundaries.
    loader = DataLoader(train_set, batch_size=tc.get('batch_size', 8), shuffle=True, num_workers=0, pin_memory=args.device.startswith("cuda"))
    device = require_device(args.device)
    precision = Precision(device, getattr(args, "precision", "fp32"))
    model = MambaSeg(ModelConfig(**c['model'])).to(device)
    diffusion = Diffusion(DiffusionConfig(**c['diffusion'])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=tc.get('lr', 1e-4), weight_decay=tc.get('weight_decay', .005))
    epochs = tc.get('epochs', 300)
    if epochs < 1:
        raise ValueError('epochs must be positive')
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    json_write(output / 'config.json', c)
    start, best, history = 0, -1., []
    if args.resume:
        ckpt = load_checkpoint(args.resume, device)
        if ckpt['config'] != c:
            raise ValueError('Resume requires identical configuration, including data and epoch horizon')
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start, best, history = ckpt['epoch'] + 1, ckpt['best_miou'], ckpt['history']
        restore_rng(ckpt['rng'])
        precision.restore(ckpt)
    for epoch in range(start, epochs):
        model.train()
        totals = {'total': 0., 'mse': 0., 'ce': 0.}
        started = time.perf_counter()
        for image, labels, _ in loader:
            image, labels = image.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with precision.autocast():
                loss = diffusion.training_loss(model, image, labels, dc.get('ignore_index', 255))
            if not torch.isfinite(loss['total']):
                raise FloatingPointError('Nonfinite training loss')
            precision.backward_step(loss['total'], optimizer, model.parameters(), tc.get('gradient_clip', 5.))
            for key in totals:
                totals[key] += float(loss[key].detach()) * image.shape[0]
        scheduler.step()
        row = {'epoch': epoch + 1, 'lr': optimizer.param_groups[0]['lr'],
               'loss': {k: v / len(train_set) for k, v in totals.items()},
               'seconds': time.perf_counter() - started}
        improved = False
        interval = tc.get('validate_every', 1)
        if interval < 1:
            raise ValueError('validate_every must be positive')
        if (epoch + 1) % interval == 0 or epoch + 1 == epochs:
            row['validation'] = evaluate(model, diffusion, val_set, device, dc.get('crop_size', 512), 'resize',
                                         diffusion.config.inference_steps, tc.get('seed', 42))
            score = row['validation']['miou']
            if score is not None and score > best:
                best, improved = score, True
        history.append(row)
        checkpoint = {'format_version': 1, 'model': model.state_dict(), 'model_config': model.config.to_dict(),
                      'diffusion_config': diffusion.config.to_dict(), 'config': c, 'optimizer': optimizer.state_dict(),
                      'scheduler': scheduler.state_dict(), 'rng': rng_state(), 'epoch': epoch,
                      'best_miou': best, 'history': history, **precision.state()}
        atomic_save(checkpoint, output / 'last.pt')
        if improved:
            atomic_save(checkpoint, output / 'best.pt')
        json_write(output / 'history.json', history)
        print(json.dumps(row, allow_nan=False), flush=True)


def restore_model(path, device, backend=None):
    c = load_checkpoint(path, device)
    model_config = dict(c['model_config'])
    if backend:
        model_config['backend'] = backend
    model = MambaSeg(ModelConfig(**model_config)).to(device)
    model.load_state_dict(c['model'])
    model.eval()
    diffusion = Diffusion(DiffusionConfig(**c['diffusion_config'])).to(device)
    return model, diffusion, c


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=2)
    sub = parser.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train')
    t.add_argument('--config', required=True)
    t.add_argument('--output', default='runs/mambaseg')
    t.add_argument('--resume')
    t.add_argument('--precision', choices=['fp32', 'fp16', 'bf16'], default='fp32')
    for name in ('evaluate', 'predict'):
        p = sub.add_parser(name)
        p.add_argument('--checkpoint', required=True)
        p.add_argument('--output', required=True)
        p.add_argument('--size', type=int, default=512)
        p.add_argument('--mode', choices=['resize', 'tile'], default='resize')
        p.add_argument('--overlap', type=int, default=128)
        p.add_argument('--steps', type=int)
        p.add_argument('--seed', type=int, default=42)
        p.add_argument('--backend', choices=['torch', 'cuda'])
        if name == 'evaluate':
            p.add_argument('--manifest', required=True)
        else:
            p.add_argument('--image', required=True)
    for p in (t, *[sub.choices[n] for n in ('evaluate', 'predict')]):
        p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('threads must be positive')
    torch.set_num_threads(args.threads)
    if args.command == 'train':
        train(args)
        return
    model, diffusion, ckpt = restore_model(args.checkpoint, args.device, args.backend)
    data_config = ckpt['config']['data']
    if args.command == 'evaluate':
        dataset = SegmentationDataset(args.manifest, data_config)
        # Reject evaluation on training/validation sources when those manifests remain accessible.
        for key in ('train', 'val'):
            source = data_config.get(key)
            if source and Path(source).is_file():
                assert_disjoint(load_manifest(source), dataset.entries)
        result = evaluate(model, diffusion, dataset, args.device, args.size, args.mode, args.steps, args.seed, args.overlap)
        result['protocol'] = {'mode': args.mode, 'size': args.size, 'steps': args.steps or diffusion.config.inference_steps,
                              'seed': args.seed, 'labels_at_original_size': True}
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        json_write(args.output, result)
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        image = read_image(args.image, data_config.get('channels', [0, 1, 2]), data_config.get('image_scale', 255)).to(args.device)
        p = predict(model, diffusion, image, args.size, args.mode, args.overlap, args.steps, args.seed)
        save_prediction(image, p, args.output)


if __name__ == '__main__':
    main()
