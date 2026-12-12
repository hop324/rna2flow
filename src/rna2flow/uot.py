import torch


def sq_dist(x, y):
    # per-dimension so eps and rho don't depend on the number of markers
    return 0.5 * torch.cdist(x, y) ** 2 / x.shape[1]


def _uniform(n, device, dtype=torch.get_default_dtype()):
    if n == 0:
        return torch.empty(0, dtype=dtype, device=device)
    return torch.full((n,), 1.0 / n, dtype=dtype, device=device)


def sinkhorn_potentials(C, a, b, eps, rho, iters=100):
    # log-domain unbalanced sinkhorn with KL marginal penalty
    tau = rho / (rho + eps) if rho is not None else 1.0
    log_a, log_b = a.log(), b.log()
    f = torch.zeros_like(a)
    g = torch.zeros_like(b)
    for _ in range(iters):
        g = -tau * eps * torch.logsumexp(log_a[:, None] + (f[:, None] - C) / eps, dim=0)
        f = -tau * eps * torch.logsumexp(log_b[None, :] + (g[None, :] - C) / eps, dim=1)
    return f, g


def uot_cost(x, y, eps=0.1, rho=1.0, iters=100, a=None, b=None):
    a = _uniform(len(x), x.device, x.dtype) if a is None else a
    b = _uniform(len(y), y.device, y.dtype) if b is None else b
    C = sq_dist(x, y)
    with torch.no_grad():
        f, g = sinkhorn_potentials(C, a, b, eps, rho, iters)

    # dual objective; gradient flows through C only (envelope theorem)
    log_plan = a.log()[:, None] + b.log()[None, :] + (f[:, None] + g[None, :] - C) / eps
    plan_mass = torch.logsumexp(log_plan.flatten(), 0).exp()
    cross = -eps * (plan_mass - a.sum() * b.sum())
    if rho is None:
        return (a * f).sum() + (b * g).sum() + cross
    marg = (
        rho * (a * (1 - torch.exp(-f / rho))).sum()
        + rho * (b * (1 - torch.exp(-g / rho))).sum()
    )
    return marg + cross


def sinkhorn_divergence(x, y, eps=0.1, rho=1.0, iters=100):
    # debiased so that S(x, x) = 0
    xy = uot_cost(x, y, eps, rho, iters)
    xx = uot_cost(x, x, eps, rho, iters)
    yy = uot_cost(y, y, eps, rho, iters)
    return xy - 0.5 * xx - 0.5 * yy


@torch.no_grad()
def kept_mass(x, y, eps=0.1, rho=1.0, iters=200):
    # fraction of each point's mass that gets transported (1 = fully matched)
    a, b = _uniform(len(x), x.device, x.dtype), _uniform(len(y), y.device, y.dtype)
    C = sq_dist(x, y)
    f, g = sinkhorn_potentials(C, a, b, eps, rho, iters)
    log_plan = a.log()[:, None] + b.log()[None, :] + (f[:, None] + g[None, :] - C) / eps
    plan = log_plan.exp()
    return plan.sum(1) / a, plan.sum(0) / b
