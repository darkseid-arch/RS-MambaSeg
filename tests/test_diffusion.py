import torch
import pytest
from mambaseg import Diffusion, DiffusionConfig
from mambaseg.modules import FreEnhance, frequency_masks, hermitian_project


def test_frequency_partition_and_hermitian_inverse():
    for height, width in [(5, 8), (8, 7)]:
        low, high = frequency_masks(height, width, .15, 'cpu')
        assert (low ^ high).all() and low[0, 0]
        z = torch.complex(torch.randn(2, 3, height, width), torch.randn(2, 3, height, width))
        projected = hermitian_project(z)
        assert torch.fft.ifft2(projected).imag.abs().max() < 1e-6
        torch.testing.assert_close(hermitian_project(projected), projected)


def test_frequency_attention_has_finite_input_and_parameter_gradients():
    module = FreEnhance(8, query_chunk=5)
    x = torch.randn(2, 8, 5, 7, requires_grad=True)
    result = module(x)
    assert result.shape == x.shape
    result.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())


def test_forward_diffusion_and_ddim_oracle():
    diffusion = Diffusion()
    clean = torch.rand(2, 4, 7, 9) * 2 - 1
    noise = torch.randn_like(clean)
    t, next_t = torch.tensor([1., .65]), torch.tensor([.2, 0.])
    noisy = diffusion.q_sample(clean, t, noise)
    torch.testing.assert_close(diffusion.predict_clean(noisy, noise, t), clean, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(diffusion.step(noisy, noise, t, next_t), diffusion.q_sample(clean, next_t, noise), rtol=1e-4, atol=1e-4)
    assert diffusion.alpha_bar(torch.ones(1)).item() < .001
    curve = diffusion.alpha_bar(torch.linspace(0, 1, 51))
    assert torch.all(curve[1:] < curve[:-1]) and curve[0] == 1


@pytest.mark.parametrize('training_mode', ['single', 'unroll'])
def test_joint_loss_backward_and_ignore_mask(small_model, training_mode):
    d = Diffusion(DiffusionConfig(train_steps=4, inference_steps=5, training_mode=training_mode))
    x = torch.rand(2, 3, 32, 32)
    y = torch.randint(0, 4, (2, 32, 32))
    y[:, :3] = 255
    loss = d.training_loss(small_model, x, y, step=3)
    assert torch.isfinite(loss['total'])
    loss['total'].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in small_model.parameters())
    with pytest.raises(ValueError, match='no valid'):
        d.training_loss(small_model, x, torch.full_like(y, 255))


def test_sampling_seed_trajectory_and_odd_shape(small_model):
    small_model.eval()
    d = Diffusion(DiffusionConfig(train_steps=4, inference_steps=5))
    image = torch.rand(1, 3, 35, 47)
    first = d.sample(small_model, image, seed=32, return_trajectory=True)
    second = d.sample(small_model, image, seed=32)
    torch.testing.assert_close(first['probabilities'], second['probabilities'], rtol=0, atol=0)
    assert first['probabilities'].shape == (1, 4, 35, 47)
    assert len(first['trajectory']) == 5 and first['trajectory'][-1]['remaining'] == 0
    torch.testing.assert_close(first['probabilities'].sum(1), torch.ones(1, 35, 47))
    torch.testing.assert_close(first['probabilities'], first['trajectory'][-1]['probabilities'])
