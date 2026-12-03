import torch

from rna2flow.uot import kept_mass, sinkhorn_divergence


def test_divergence_zero_on_same_cloud():
    x = torch.randn(200, 5)
    assert abs(sinkhorn_divergence(x, x).item()) < 1e-4


def test_divergence_grows_with_shift():
    x = torch.randn(200, 5)
    near = sinkhorn_divergence(x, x + 0.5).item()
    far = sinkhorn_divergence(x, x + 2.0).item()
    assert 0 < near < far


def test_gradient_pulls_toward_target():
    x = torch.randn(100, 3, requires_grad=True)
    y = torch.randn(100, 3) + 3.0
    sinkhorn_divergence(x, y).backward()
    # moving against the gradient should move x toward +3
    assert (-x.grad).mean() > 0


def test_outlier_cluster_is_dropped():
    # target has an extra far-away cluster that the source has no match for
    x = torch.randn(300, 2)
    y = torch.cat([torch.randn(270, 2), torch.randn(30, 2) + 20])
    _, kept_y = kept_mass(x, y, eps=0.1, rho=1.0)
    assert kept_y[:270].mean() > 0.5
    assert kept_y[270:].mean() < 0.1
