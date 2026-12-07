import torch
from mambaseg.scan import selective_scan_torch, scan_sequences, merge_sequences


def sequential(u, delta, A, B, C, D):
    state = torch.zeros(u.shape[0], u.shape[1], A.shape[1])
    outputs = []
    for i in range(u.shape[-1]):
        state = (delta[..., i, None] * A).exp() * state + delta[..., i, None] * B[:, None, :, i] * u[..., i, None]
        outputs.append((state * C[:, None, :, i]).sum(-1) + D * u[..., i])
    return torch.stack(outputs, -1)


def test_chunked_scan_matches_recurrence_and_gradients():
    values = [torch.randn(2, 3, 19), torch.rand(2, 3, 19) * .1, -torch.rand(3, 2),
              torch.randn(2, 2, 19), torch.randn(2, 2, 19), torch.randn(3)]
    parallel_args = [x.clone().requires_grad_() for x in values]
    sequential_args = [x.clone().requires_grad_() for x in values]
    actual = selective_scan_torch(*parallel_args, chunk_size=5)
    expected = sequential(*sequential_args)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    actual.square().sum().backward()
    expected.square().sum().backward()
    for a, b in zip(parallel_args, sequential_args):
        torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=2e-5)


def test_four_direction_inverse_for_rectangular_maps():
    x = torch.arange(2 * 3 * 5 * 7).reshape(2, 3, 5, 7).float()
    torch.testing.assert_close(merge_sequences(scan_sequences(x), 5, 7), 4 * x)
