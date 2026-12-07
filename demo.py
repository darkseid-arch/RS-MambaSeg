"""Train a compact complete model and export an offline denoising explorer."""
import argparse
import base64
import io
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageDraw
import torch
from mambaseg import MambaSeg, ModelConfig, Diffusion, DiffusionConfig
from mambaseg.checkpoint import seed_everything, atomic_save
from mambaseg.inference import PALETTE, save_prediction
from mambaseg.metrics import SegmentationMetrics
from mambaseg.synthetic import make_scene, CLASSES


def png(array):
    stream = io.BytesIO()
    Image.fromarray(array).save(stream, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')


def binary(array):
    return base64.b64encode(array.tobytes()).decode('ascii')


@torch.no_grad()
def diagnostic_loss(model, diffusion, images, targets):
    """Compare a fixed noise/time batch without changing training RNG."""
    model.eval()
    noise = torch.randn((2, model.config.num_classes, *targets.shape[-2:]), generator=torch.Generator().manual_seed(91))
    result = diffusion.training_loss(model, images[:2], targets[:2], step=10, noise=noise)
    return {key: float(result[key]) for key in ('total', 'mse', 'ce')}


def export_html(image, labels, trajectory, summary):
    payload = {'size': image.shape[0], 'rgb': binary(image), 'truth': binary(labels.astype('uint8')),
               'maps': [binary(step['probabilities'][0].numpy().astype('<f4')) for step in trajectory],
               'remaining': [step['remaining'] for step in trajectory], 'classes': CLASSES, 'palette': PALETTE[:4].tolist()}
    template = Path(__file__).with_name('mambaseg').joinpath('viewer.html').read_text(encoding='utf-8')
    return template.replace('__INPUT__', png(image)).replace('__TRUTH__', png(PALETTE[labels])).replace('__DATA__', json.dumps(payload)).replace('__UPDATES__', str(summary['updates']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='artifacts/demo')
    parser.add_argument('--updates', type=int, default=300)
    parser.add_argument('--size', type=int, default=48)
    parser.add_argument('--sample-steps', type=int, default=8)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if args.updates < 1 or args.size < 32 or args.sample_steps < 1 or args.threads < 1:
        parser.error('Positive updates/sample-steps/threads and size>=32 required')
    torch.set_num_threads(args.threads)
    seed_everything(24)
    started = time.perf_counter()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    cfg = ModelConfig(num_classes=4, widths=(8, 12, 16, 24), depths=(1, 1, 1, 1), state_dim=2, expansion=1)
    model = MambaSeg(cfg)
    dc = DiffusionConfig(inference_steps=args.sample_steps, training_mode='single')
    diffusion = Diffusion(dc)
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    examples = [make_scene(seed, args.size) for seed in range(21, 29)]
    images = torch.stack([torch.from_numpy(x).permute(2, 0, 1).float() / 255 for x, _ in examples])
    targets = torch.stack([torch.from_numpy(y) for _, y in examples])
    fixed_loss_before = diagnostic_loss(model, diffusion, images, targets)
    losses = []
    for update in range(args.updates):
        model.train()
        ids = [update % len(examples), (update + 3) % len(examples)]
        optimizer.zero_grad(set_to_none=True)
        loss = diffusion.training_loss(model, images[ids], targets[ids])['total']
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite demo loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        if (update + 1) % 25 == 0:
            print(f'Demo update {update+1}/{args.updates}: loss={losses[-1]:.4f}', flush=True)
    image, labels = make_scene(901, args.size)
    x = torch.from_numpy(image).permute(2, 0, 1).float()[None] / 255
    model.eval()
    result = diffusion.sample(model, x, seed=17, return_trajectory=True)
    p = result['probabilities'][0]
    save_prediction(x[0], p, out)
    Image.fromarray(image).save(out / 'input.png')
    Image.fromarray(labels.astype('uint8')).save(out / 'reference.png')
    metric = SegmentationMetrics(4)
    metric.update(p.argmax(0).numpy(), labels)
    summary = {'scope': 'Procedural software demonstration only; no benchmark accuracy claim.',
               'seed': 24, 'held_out_seed': 901, 'sampling_seed': 17, 'training_examples': 8,
               'updates': args.updates, 'size': args.size, 'inference_steps': args.sample_steps,
               'training_mode': dc.training_mode, 'optimizer': 'Adam, lr=0.002 (demo only)',
               'parameters': sum(p.numel() for p in model.parameters()),
               'loss_first': losses[0], 'loss_last': losses[-1], 'loss_first_20_mean': float(np.mean(losses[:20])),
               'loss_last_20_mean': float(np.mean(losses[-20:])), 'seconds': time.perf_counter() - started,
               'fixed_training_batch_diagnostic': {'step': 10, 'noise_seed': 91, 'before': fixed_loss_before,
                                                   'after': diagnostic_loss(model, diffusion, images, targets)},
               'synthetic_metrics': metric.results(), 'model_config': cfg.to_dict(), 'diffusion_config': dc.to_dict()}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    config = {'data': {'num_classes': 4, 'channels': [0, 1, 2], 'image_scale': 255, 'label_mode': 'indexed'}}
    atomic_save({'model': model.state_dict(), 'model_config': cfg.to_dict(), 'diffusion_config': dc.to_dict(),
                 'config': config, 'demo_summary': summary}, out / 'demo.pt')
    (out / 'MambaSeg_Demo.html').write_text(export_html(image, labels, result['trajectory'], summary), encoding='utf-8')
    canvas = Image.new('RGB', (900, 356), '#102333')
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 15), 'MambaSeg | conditional diffusion segmentation', fill='white')
    panels = [image, PALETTE[p.argmax(0).numpy()], PALETTE[labels]]
    for i, (panel, name) in enumerate(zip(panels, ['Procedural input', 'Model prediction', 'Synthetic reference'])):
        draw.text((20 + i * 300, 44), name, fill='#b9cde0')
        canvas.paste(Image.fromarray(panel).resize((270, 270), Image.Resampling.NEAREST), (20 + i * 300, 70))
    canvas.save(out / 'preview.png')
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
