import torch

from tfmplayground.priors import Prior
from tfmplayground.utils import has_constant_targets, make_bucket_borders


class SometimesConstantPrior(Prior):
    """gives a table with constant train targets in every other batch"""

    def __init__(self) -> None:
        self.calls = 0

    def batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        self.calls += 1
        x, y = torch.randn(batch_size, 30, 2), torch.randn(batch_size, 30)
        if self.calls % 2 == 0:
            y[0, :20] = 0.1
        return x[:, :20], y[:, :20], x[:, 20:], y[:, 20:]


def test_has_constant_targets():
    """Constant and almost constant train targets should be found in any table, normal ones at any scale should not."""
    torch.manual_seed(0)
    y_train, y_test = torch.randn(2, 20), torch.randn(2, 10)
    assert not has_constant_targets(y_train, y_test)
    assert not has_constant_targets(1e-6 * y_train, 1e-6 * y_test)

    constant = y_train.clone()
    constant[1] = 0.1
    assert has_constant_targets(constant, y_test)
    assert has_constant_targets(constant, torch.full_like(y_test, 0.1))

    almost_constant = y_train.clone()
    almost_constant[1] *= 1e-6
    assert has_constant_targets(almost_constant, y_test)


def test_bucket_borders_leave_out_constant_targets():
    """Constant tables should neither repeat a border nor push the outer borders out to huge values."""
    torch.manual_seed(0)
    borders = make_bucket_borders(SometimesConstantPrior(), num_buckets=100, batch_size=2, min_targets=5000)
    assert (borders.diff() > 0).all()
    assert borders.abs().max() < 10
