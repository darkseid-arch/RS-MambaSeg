from argparse import Namespace
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import run
from mambaseg.checkpoint import load_checkpoint
from mambaseg.data import SegmentationDataset
from mambaseg.inference import predict
from mambaseg.synthetic import make_scene


def test_train_resume_evaluate_predict(tmp_path, monkeypatch):
    groups = {}
    for split, seeds in [('train', [1, 2]), ('val', [3]), ('test', [4])]:
        rows = []
        for seed in seeds:
            rgb, y = make_scene(seed, 32)
            Image.fromarray(rgb).save(tmp_path / f'{seed}.png')
            Image.fromarray(y.astype('uint8')).save(tmp_path / f'{seed}_mask.png')
            rows.append({'image': f'{seed}.png', 'mask': f'{seed}_mask.png', 'group': str(seed)})
        path = tmp_path / f'{split}.json'
        path.write_text(json.dumps(rows))
        groups[split] = str(path)
    c = {'model': {'num_classes': 4, 'widths': [8, 12, 16, 24], 'depths': [1, 1, 1, 1], 'state_dim': 2, 'expansion': 1},
         'diffusion': {'train_steps': 4, 'inference_steps': 2, 'training_mode': 'single'},
         'data': dict(groups, num_classes=4, crop_size=32, label_mode='indexed', patches_per_scene=1),
         'training': {'epochs': 2, 'batch_size': 2, 'seed': 5, 'lr': .001}}
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(c))
    original_save = run.atomic_save
    def capture_epoch_one(value, path):
        original_save(value, path)
        if value['epoch'] == 0 and Path(path).name == 'last.pt':
            original_save(value, tmp_path / 'epoch1.pt')
    monkeypatch.setattr(run, 'atomic_save', capture_epoch_one)
    run.train(Namespace(config=str(config), output=str(tmp_path / 'baseline'), resume=None, device='cpu'))
    monkeypatch.setattr(run, 'atomic_save', original_save)
    run.train(Namespace(config=str(config), output=str(tmp_path / 'resume'), resume=str(tmp_path / 'epoch1.pt'), device='cpu'))
    first = load_checkpoint(tmp_path / 'baseline/last.pt')
    second = load_checkpoint(tmp_path / 'resume/last.pt')
    for key in first['model']:
        torch.testing.assert_close(first['model'][key], second['model'][key], rtol=0, atol=0)
    assert first['history'][-1]['loss'] == second['history'][-1]['loss']
    model, diffusion, checkpoint = run.restore_model(tmp_path / 'baseline/best.pt', 'cpu')
    dataset = SegmentationDataset(groups['test'], checkpoint['config']['data'])
    metrics = run.evaluate(model, diffusion, dataset, 'cpu', 32, 'resize', 2, 1)
    assert metrics['valid_pixels'] == 32 * 32 and 0 <= metrics['miou'] <= 1
    x = torch.rand(3, 35, 49)
    probability = predict(model, diffusion, x, 32, 'tile', overlap=8, steps=1)
    assert probability.shape == (4, 35, 49) and torch.isfinite(probability).all()
    torch.testing.assert_close(probability.sum(0), torch.ones(35, 49))
