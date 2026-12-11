import numpy as np
import torch

from .uot import sinkhorn_divergence


def pooled_loss(gen, real, ot_cfg):
    return sinkhorn_divergence(gen, real, ot_cfg["eps"], ot_cfg["rho"], ot_cfg["iters"])


def per_population_loss(gen, gen_pop, real, real_pop, ot_cfg, min_cells=5):
    # each population weighted equally so rare ones are not ignored
    losses = []
    for p in np.intersect1d(gen_pop, real_pop):
        gi, ri = gen_pop == p, real_pop == p
        if gi.sum() < min_cells or ri.sum() < min_cells:
            continue
        gi_tensor = torch.as_tensor(gi, dtype=torch.bool, device=gen.device)
        ri_tensor = torch.as_tensor(ri, dtype=torch.bool, device=real.device)
        losses.append(
            sinkhorn_divergence(
                gen[gi_tensor],
                real[ri_tensor],
                ot_cfg["eps"],
                ot_cfg["rho"],
                ot_cfg["iters"],
            )
        )
    if not losses:
        return gen.sum() * 0
    return torch.stack(losses).mean()


def sample_loss(model, data, sid, cfg, gen=None):
    tcfg, ot_cfg = cfg["train"], cfg["ot"]
    x_rna, rna_pop = data.rna_cells(sid, tcfg["rna_cells_per_sample"], gen)
    x_flow, flow_pop = data.flow_cells(sid, tcfg["flow_cells_per_sample"], gen)
    fake = model(x_rna)

    loss = pooled_loss(fake, x_flow, ot_cfg)
    w = tcfg.get("per_pop_weight", 0.0)
    if w > 0 and rna_pop is not None and flow_pop is not None:
        loss = loss + w * per_population_loss(fake, rna_pop, x_flow, flow_pop, ot_cfg)
    return loss
