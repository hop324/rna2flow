"""Transfer observed flow labels to RNA cells through an unbalanced OT plan."""

import torch

from .uot import _uniform, sinkhorn_potentials, sq_dist


@torch.no_grad()
def transport_class_mass(generated, flow, class_index, n_classes, ot_cfg):
    """Return transported mass by class, relative to each source cell's input mass."""
    a = _uniform(len(generated), generated.device, generated.dtype)
    b = _uniform(len(flow), flow.device, flow.dtype)
    cost = sq_dist(generated, flow)
    eps = ot_cfg["eps"]
    f, g = sinkhorn_potentials(cost, a, b, eps, ot_cfg["rho"], ot_cfg["iters"])
    log_plan = (
        a.log()[:, None] + b.log()[None, :] + (f[:, None] + g[None, :] - cost) / eps
    )
    mass = torch.zeros(
        (len(generated), n_classes), dtype=torch.float64, device=generated.device
    )
    for label in torch.unique(class_index):
        log_mass = torch.logsumexp(log_plan[:, class_index == label], dim=1)
        mass[:, label] = (log_mass.double() - a.log().double()).exp()
    return mass
