"""Count model parameters and optionally run one denoising network call."""
import argparse
import json
from pathlib import Path
import time
import torch
from mambaseg import MambaSeg, ModelConfig, Diffusion, DiffusionConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/potsdam.json')
    parser.add_argument('--height', type=int, default=64)
    parser.add_argument('--width', type=int, default=80)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', default='artifacts/model_profile.json')
    args = parser.parse_args()
    if min(args.height, args.width) < 1:
        parser.error('Image dimensions must be positive')
    torch.set_num_threads(2)
    torch.manual_seed(7)
    config = json.loads(Path(args.config).read_text(encoding='utf-8'))
    model = MambaSeg(ModelConfig(**config['model'])).to(args.device).eval()
    diffusion = Diffusion(DiffusionConfig(**config['diffusion'])).to(args.device)
    x = torch.rand(1, model.config.in_channels, args.height, args.width, device=args.device)
    noisy = torch.randn(1, model.config.num_classes, args.height, args.width, device=args.device)
    t = x.new_full((1,), .5)
    started = time.perf_counter()
    with torch.no_grad():
        eps = model(x, noisy, t, diffusion.coefficients(t))
    if args.device.startswith('cuda'):
        torch.cuda.synchronize()
    summary = {'parameters': sum(p.numel() for p in model.parameters()), 'input_shape': list(x.shape),
               'output_shape': list(eps.shape), 'finite': bool(torch.isfinite(eps).all()),
               'single_denoiser_call_seconds': time.perf_counter() - started,
               'device': args.device, 'torch_version': torch.__version__,
               'terminal_alpha_bar': float(diffusion.alpha_bar(x.new_ones(1))[0]),
               'model_config': model.config.to_dict(), 'scope': 'One forward call; not full diffusion latency or paper benchmark complexity.'}
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
