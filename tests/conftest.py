import torch
import pytest
from mambaseg import MambaSeg, ModelConfig


@pytest.fixture(autouse=True)
def cpu_seed():
    torch.set_num_threads(2)
    torch.manual_seed(7)


@pytest.fixture
def small_model():
    return MambaSeg(ModelConfig(num_classes=4, widths=(8, 12, 16, 24), depths=(1, 1, 1, 1), state_dim=2, expansion=1))
