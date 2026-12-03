import torch

from rna2flow.data import PairedData, make_donor_split
from rna2flow.losses import sample_loss
from rna2flow.models import RNA2Flow
from rna2flow.synthetic import simulate

CFG = {
    "ot": {"eps": 0.1, "rho": 1.0, "iters": 30},
    "train": {"rna_cells_per_sample": 64, "flow_cells_per_sample": 128, "per_pop_weight": 1.0},
}


def test_one_step(tmp_path):
    simulate(tmp_path, n_donors=6, timepoints=1, n_genes=50, n_markers=6, rna_cells=(100, 120), flow_cells=(150, 200))
    split = make_donor_split(tmp_path / "samples.csv", tmp_path / "split.json")
    data = PairedData(tmp_path)
    data.standardize_flow(*data.flow_stats(split["train"]))

    model = RNA2Flow(len(data.genes), len(data.markers), latent_dim=8, noise_dim=2, hidden=(32,))
    loss = sample_loss(model, data, split["train"][0], CFG)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in model.parameters())
